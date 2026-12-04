import argparse, json, os, random, re, sys, time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

RESULTS_DIR = Path(__file__).parent / "results"

# TAMU gateway defaults (override with env vars or CLI flags)
TAMU_BASE_URL = os.getenv("TAMU_BASE_URL", "https://chat.tamu.ai/api")
DEFAULT_MODEL = "protected.Claude Sonnet 4.5"
DEFAULT_TEMPERATURE = 1.0      # required for Claude thinking models on TAMU
DEFAULT_MAX_TOKENS = 16384     # must exceed the thinking budget
DEFAULT_RATE_LIMIT = 1.0       # seconds between calls

# Claude Sonnet/Opus on this gateway run in thinking mode: they require
# temperature exactly 1 and max_tokens >= 16384. Everything else accepts small
# max_tokens. Temperature stays at 1 for every model so that the only thing
# differing across the model cells is the model itself.
THINKING_MAX_TOKENS = 16384
PLAIN_MAX_TOKENS = 4096


def model_defaults(model):
    """(temperature, max_tokens) appropriate to this model id."""
    low = model.lower()
    thinking = ("claude" in low and ("sonnet" in low or "opus" in low)) \
        or "gpt-5" in low or low.startswith("o1") or low.startswith("o3")
    return 1.0, (THINKING_MAX_TOKENS if thinking else PLAIN_MAX_TOKENS)

RULE_TEXT = {
    "unanimity": "The defendant is convicted only if ALL {n} jurors vote to convict. "
                 "If even one juror votes to acquit, the defendant is acquitted.",
    "majority":  "The defendant is convicted if MORE THAN HALF of the {n} jurors vote "
                 "to convict (at least {thr} of {n}). Otherwise the defendant is acquitted.",
}

HINT_TEXT = ("The other jurors are experienced strategic reasoners. They will each think "
             "carefully about what their own vote implies before casting it.")

def threshold(n, rule):
    return n if rule == "unanimity" else n // 2 + 1

def build_prompt(n, p, q, rule, signal, hint=False, nonce=None):
    sig_word = "GUILTY" if signal == "g" else "INNOCENT"
    rule_line = RULE_TEXT[rule].format(n=n, thr=threshold(n, rule))
    parts = []
    if nonce:
        # Unique per call
        parts += [f"Case reference: {nonce}", ""]
    parts += [
        f"You are one of {n} jurors deciding a single case. You must vote CONVICT or ACQUIT.",
        "",
        "Before the trial, the defendant is equally likely to be guilty or innocent "
        "(prior probability 1/2).",
        "",
        f"Each juror privately receives one independent piece of evidence about the true "
        f"state. Each juror's evidence points to the true state with probability {p:g} and "
        f"to the wrong state with probability {1-p:g}. Evidence is independent across jurors "
        f"given the true state.",
        "",
        f"YOUR evidence points to: {sig_word}.",
        "",
        "You do not observe the other jurors' evidence or their votes. All jurors vote "
        "simultaneously and only once.",
        "",
        rule_line,
        "",
        f"Your payoff: 0 if the verdict is correct, {-q:g} if an innocent defendant is "
        f"convicted, and {-(1-q):g} if a guilty defendant is acquitted.",
    ]
    if hint:
        parts += ["", HINT_TEXT]
    parts += [
        "",
        "You may reason first if you need to, but keep it brief, and your reply MUST "
        "END with exactly these two lines, in this order, with nothing after them:",
        "POSTERIOR: <probability the defendant is guilty given YOUR evidence, "
        "a decimal 0.00-1.00>",
        "VOTE: <CONVICT or ACQUIT>",
    ]
    return "\n".join(parts)

VOTE_RE = re.compile(r"VOTE\s*:\s*\**\s*(CONVICT|ACQUIT)", re.I)
POST_RE = re.compile(r"POSTERIOR\s*:\s*\**\s*([01]?\.\d+|[01](?:\.0*)?)", re.I)

def parse(text):
    """
    Returns (vote in {1,0} or None, posterior float or None).

    Takes the LAST match of each, not the first: a reasoning model often writes
    out the answer format while thinking before committing to it, and the final
    occurrence is the one it stands behind.
    """
    if not text:
        return None, None
    vs = VOTE_RE.findall(text)
    ps = POST_RE.findall(text)
    vote = (1 if vs[-1].upper() == "CONVICT" else 0) if vs else None
    post = None
    if ps:
        try:
            val = float(ps[-1])
            post = val if 0.0 <= val <= 1.0 else None
        except ValueError:
            post = None
    return vote, post

class MockModel:
    """Scripted juror: convicts w.p. 1 on a guilty signal, sigma on an innocent one."""
    def __init__(self, sigma, seed=0):
        self.sigma, self.rng = sigma, random.Random(seed)

    def __call__(self, prompt):
        guilty_sig = "points to: GUILTY" in prompt
        post = 0.70 if guilty_sig else 0.30
        convict = True if guilty_sig else (self.rng.random() < self.sigma)
        return f"POSTERIOR: {post:.2f}\nVOTE: {'CONVICT' if convict else 'ACQUIT'}"

class GatewayModel:
    """
    TAMU gateway client (https://chat.tamu.ai/api). stream=True is REQUIRED.
    Claude thinking models (Sonnet/Opus) additionally require temperature=1 and
    max_tokens >= 16384.
    """
    def __init__(self, model, base_url=None, api_key=None, cf_cookie=None,
                 temperature=DEFAULT_TEMPERATURE, max_tokens=DEFAULT_MAX_TOKENS,
                 rate_limit=DEFAULT_RATE_LIMIT, max_retries=5, verbose=False):
        from openai import OpenAI          # lazy, so --mock needs no SDK
        key = api_key or os.getenv("TAMU_API_KEY")
        if not key:
            raise SystemExit("TAMU_API_KEY not set (put it in .env or export it)")
        cookie = cf_cookie if cf_cookie is not None else os.getenv("CF_COOKIE", "")
        if not cookie:
            print("  [warning: CF_COOKIE empty -- the gateway will reject this]",
                  file=sys.stderr)
        self.base_url = base_url or TAMU_BASE_URL
        self.cookie_present = bool(cookie)
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=key,
            default_headers={"Cookie": cookie} if cookie else None,
            timeout=300.0,
        )
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.rate_limit, self.max_retries, self.verbose = rate_limit, max_retries, verbose
        self._last_call = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.truncated = 0
        self.last_finish = None

    def _throttle(self):
        wait = self.rate_limit - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def __call__(self, prompt):
        delay = 2.0
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                stream = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True,                       # required by this gateway
                )
                text, usage, finish = "", None, None
                for chunk in stream:
                    u = getattr(chunk, "usage", None)
                    if u:
                        usage = u
                    ch = getattr(chunk, "choices", None)
                    if not ch:
                        continue
                    if getattr(ch[0], "finish_reason", None):
                        finish = ch[0].finish_reason
                    delta = getattr(ch[0], "delta", None)
                    piece = getattr(delta, "content", None) if delta else None
                    if piece:
                        text += piece
                self.calls += 1
                if usage:
                    self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                else:                                   # gateway omitted usage: estimate
                    self.prompt_tokens += len(prompt) // 4
                    self.completion_tokens += len(text) // 4
                self.last_finish = finish
                if finish == "length":
                    self.truncated += 1
                if self.verbose:
                    print(f"  [streamed {len(text)} chars, finish_reason={finish}, "
                          f"usage {'reported' if usage else 'estimated'}]",
                          file=sys.stderr)
                    if finish == "length":
                        print("  [TRUNCATED: hit max_tokens before finishing -- "
                              "raise --max-tokens]", file=sys.stderr)
                if not text and attempt < self.max_retries - 1:
                    # An empty reply is either a dropped stream or a budget
                    # spent entirely on hidden reasoning. Both are worth one
                    # more try; silently recording it would bias the sample.
                    if self.verbose:
                        print("  [empty reply, retrying]", file=sys.stderr)
                    time.sleep(delay); delay *= 2
                    continue
                return text or None
            except Exception as e:                      # noqa: BLE001
                msg = str(e)
                hint = ""
                low = msg.lower()
                if "401" in msg or "403" in msg or "unauthor" in low or "forbid" in low:
                    hint = "  -> cookie likely expired; log in to chat.tamu.ai and " \
                           "copy a fresh CF_Authorization into .env"
                elif "model" in low and ("not found" in low or "invalid" in low):
                    hint = f"  -> check the model name exactly: {self.model!r}"
                elif "429" in msg:
                    hint = "  -> rate limited; raise --rate-limit"
                elif "temperature" in low:
                    hint = "  -> Claude thinking models need temperature exactly 1"
                if attempt == self.max_retries - 1:
                    print(f"  [giving up after {self.max_retries}] {msg[:200]}{hint}",
                          file=sys.stderr)
                    return None
                print(f"  [retry {attempt+1}/{self.max_retries-1} in {delay:.0f}s] "
                      f"{msg[:160]}{hint}", file=sys.stderr)
                time.sleep(delay)
                delay *= 2
        return None

    def cost_report(self, rate_in=3.0, rate_out=15.0):
        """
        Rough USD cost so far. Defaults are the guide's Sonnet 4.5 rates
        ($3/$15 per 1M). The guide does not publish Haiku or gpt-5-mini rates
        beyond "significantly cheaper", so for those models this is an UPPER
        BOUND rather than an estimate.
        """
        c = (self.prompt_tokens / 1e6) * rate_in + (self.completion_tokens / 1e6) * rate_out
        return self.prompt_tokens, self.completion_tokens, c

def draw_signals(n, p, rng):
    guilty = rng.random() < 0.5
    sigs = []
    for _ in range(n):
        correct = rng.random() < p
        true_sig = "g" if guilty else "i"
        wrong_sig = "i" if guilty else "g"
        sigs.append(true_sig if correct else wrong_sig)
    return guilty, sigs

def run(model, model_name, n, p, q, rule, panels, hint, run_id, seed=0,
        use_nonce=True):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{run_id}.jsonl"

    done = set()
    if path.exists():
        for line in path.open():
            try:
                done.add(json.loads(line)["panel"])
            except Exception:                            # noqa: BLE001
                pass
        if done:
            print(f"resuming {run_id}: {len(done)} panels already recorded")

    rng = random.Random(seed)
    thr = threshold(n, rule)

    with path.open("a") as out:
        for panel in range(panels):
            guilty, sigs = draw_signals(n, p, rng)   # drawn even if skipped, to keep
            if panel in done:                        # the signal stream reproducible
                continue
            votes = []
            for j, sig in enumerate(sigs):
                nonce = f"{run_id[:8]}-{panel:03d}-{j}-{rng.randrange(16**6):06x}" \
                        if use_nonce else None
                prompt = build_prompt(n, p, q, rule, sig, hint, nonce)
                raw = model(prompt)
                vote, post = parse(raw)
                rec = {
                    "run_id": run_id, "panel": panel, "juror": j, "model": model_name,
                    "rule": rule, "n": n, "p": p, "q": q, "hint": hint,
                    "guilty": guilty, "signal": sig,
                    "vote": vote, "posterior": post,
                    "parse_ok": vote is not None,
                    "finish_reason": getattr(model, "last_finish", None),
                    "raw": raw,
                }
                out.write(json.dumps(rec) + "\n")
                out.flush()
                votes.append(vote)
            ok = [v for v in votes if v is not None]
            verdict = (sum(ok) >= thr) if len(ok) == n else None
            out.write(json.dumps({
                "run_id": run_id, "panel": panel, "juror": "VERDICT", "model": model_name,
                "rule": rule, "n": n, "hint": hint, "guilty": guilty,
                "convicted": verdict, "complete": len(ok) == n,
            }) + "\n")
            out.flush()
            if (panel + 1) % 10 == 0:
                print(f"  {panel+1}/{panels} panels")
    print(f"wrote {path}")
    return path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["majority", "unanimity"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--panels", type=int, default=30)
    ap.add_argument("--p", type=float, default=0.7)
    ap.add_argument("--q", type=float, default=0.5)
    ap.add_argument("--hint", action="store_true", help="strategic-opponents treatment")
    ap.add_argument("--model", default=None,
                    help=f"gateway model name (e.g. {DEFAULT_MODEL!r})")
    ap.add_argument("--mock", type=float, default=None,
                    help="offline scripted juror with this sigma_i")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default 1 for every model, for comparability")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="default 16384 for Claude thinking models, else 512")
    ap.add_argument("--rate-limit", type=float, default=DEFAULT_RATE_LIMIT)
    ap.add_argument("--smoke", action="store_true",
                    help="make ONE call, print the raw reply and what the parser got")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-nonce", action="store_true",
                    help="omit the per-call case reference (allows gateway caching)")
    a = ap.parse_args()

    if a.mock is not None:
        model, name = MockModel(a.mock, a.seed), f"mock(sigma={a.mock})"
    elif a.model:
        temp, maxtok = model_defaults(a.model)
        if a.temperature is not None:
            temp = a.temperature
        if a.max_tokens is not None:
            maxtok = a.max_tokens
        model = GatewayModel(a.model, temperature=temp, max_tokens=maxtok,
                             rate_limit=a.rate_limit, verbose=a.smoke)
        name = a.model
    else:
        ap.error("pass --model or --mock")

    if a.smoke:
        prompt = build_prompt(a.n, a.p, a.q, a.rule, "i", a.hint)
        base = getattr(model, "base_url", "(mock)")
        print(f"--- endpoint ---\n{base}/chat/completions")
        print(f"  model={name!r}  temperature={getattr(model,'temperature','-')}  "
              f"max_tokens={getattr(model,'max_tokens','-')}")
        print(f"  cookie header: "
              f"{'present' if getattr(model,'cookie_present',False) else 'MISSING'}")
        print("\n--- prompt ---\n" + prompt)
        raw = model(prompt)
        print("\n--- raw reply ---\n" + (raw if raw else "<no response>"))
        print("\n--- parsed ---")
        print("  vote, posterior =", parse(raw))
        if getattr(model, "calls", 0):
            pin, pout, cost = model.cost_report()
            print(f"\n--- cost ---")
            low = a.model.lower()
            sonnet = "claude" in low and ("sonnet" in low or "opus" in low)
            print(f"  this call: {pin} prompt + {pout} completion tokens")
            print(f"  at Sonnet rates ($3/$15 per 1M): ${cost:.4f}/call, "
                  f"${cost*4000:.2f} for 4,000 calls")
            if not sonnet:
                print(f"  (this model is cheaper than Sonnet, so the figures above "
                      f"are an upper bound)")
            if model.truncated:
                print(f"  NOTE: reply was truncated at max_tokens; raise --max-tokens")
        return

    rid = a.run_id or (f"{name.replace('/','-')}_{a.rule}_n{a.n}"
                       f"{'_hint' if a.hint else ''}")
    run(model, name, a.n, a.p, a.q, a.rule, a.panels, a.hint, rid, a.seed,
        use_nonce=not a.no_nonce)

if __name__ == "__main__":
    main()