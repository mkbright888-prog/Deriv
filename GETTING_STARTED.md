# Getting Started — a beginner's step-by-step guide

This walks you from zero to watching the swarm make **paper** (pretend) trades
safely. Take it one step at a time. You do **not** need to understand the code.

> 💡 **Golden rule:** the system starts in **paper mode**, which means it only
> *analyses* — it never sends a real order. You'll stay there until you
> deliberately change it. Start on a **demo** Deriv account regardless.

---

## What you'll need (free)

- A computer (Windows, macOS, or Linux)
- **Python 3.11 or newer**
- A **Deriv account** (comes with a free demo wallet of virtual money)
- At least **one** free AI key (Groq is the easiest). All three is better.

Total time: ~20–30 minutes.

---

## Step 1 — Install Python

1. Go to <https://www.python.org/downloads/> and install Python 3.11+.
   - **Windows:** during install, tick **“Add Python to PATH”** (important!).
   - **macOS:** the installer from python.org is fine.
2. Check it worked. Open a terminal:
   - **Windows:** press `Win`, type **PowerShell**, open it.
   - **macOS:** open **Terminal** (Cmd+Space → “Terminal”).
   - Type this and press Enter:
     ```bash
     python --version
     ```
     If it says `Python 3.11.x` (or higher), you're good. If “command not found”,
     try `python3 --version` and use `python3` everywhere below.

---

## Step 2 — Download the code

The project lives on a branch called **`ccr-7e6afbfb-239oek`** (not `main`).

**Easiest (no Git needed):**
1. Open <https://github.com/mkbright888-prog/Deriv> in your browser.
2. Click the branch dropdown (says `main`) → choose **`ccr-7e6afbfb-239oek`**.
3. Click the green **Code** button → **Download ZIP**.
4. Unzip it. You'll get a folder like `Deriv-ccr-7e6afbfb-239oek`.

**Or with Git:**
```bash
git clone https://github.com/mkbright888-prog/Deriv.git
cd Deriv
git checkout ccr-7e6afbfb-239oek
```

Now **open a terminal inside that folder** (the one containing `main.py`):
- **Windows:** in File Explorer, open the folder, click the address bar, type
  `powershell`, press Enter.
- **macOS:** drag the folder onto the Terminal icon, or `cd ` then drag the
  folder into the terminal and press Enter.

Confirm you're in the right place:
```bash
ls        # macOS/Linux      (Windows PowerShell: dir)
```
You should see `main.py`, `configure.py`, `requirements.txt`, etc.

---

## Step 3 — Install the project's dependencies

Create an isolated environment (keeps things tidy) and install the libraries:

```bash
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
  - If blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.
- **macOS/Linux:** `source .venv/bin/activate`

Your prompt now shows `(.venv)`. Install:
```bash
pip install -r requirements.txt
```
Wait for it to finish (a minute or two).

> From now on, whenever you come back, just reopen the terminal in this folder
> and run the **activate** command again before using the bot.

---

## Step 4 — Get your free AI keys

You need at least one; the swarm works best with all three. Open each link,
sign in, create a key, and copy it somewhere temporary.

| Provider | Link | Notes |
|---|---|---|
| **Groq** (easiest) | <https://console.groq.com/keys> | Fast, generous free tier |
| **Google Gemini** | <https://aistudio.google.com/app/apikey> | Free tier |
| **Nvidia NIM** | <https://build.nvidia.com/> → *Get API Key* | Free credits |

Now save them into the bot:
```bash
python configure.py
```
Choose **5) Enter LLM API keys**, paste each key when asked (typing is hidden —
that's normal), press Enter to skip any you don't have yet.

---

## Step 5 — Connect your Deriv account

1. Create a free account at <https://deriv.com> if you don't have one. You
   automatically get a **demo** account with virtual money — we'll use that.

**The simplest way (paste a token):**
1. Go to <https://app.deriv.com/account/api-token>.
2. Make sure your **demo (virtual)** account is selected (top-left account switcher).
3. Create a token: tick the **Read** and **Trade** scopes, name it e.g. `swarm`,
   click **Create**, and copy the token.
4. Save it:
   ```bash
   python configure.py token
   ```
   Paste the token, press Enter.

**Or the nicer way (Sign in with Deriv):** this needs a one-time app setup —
create a free app at <https://api.deriv.com/dashboard>, set its **OAuth Redirect
URL** to `http://localhost:8765/`, then run `python configure.py login`. The
paste-a-token method above is simpler for your first run.

Check everything is set:
```bash
python configure.py status
```
You want to see your LLM count ≥ 1 and **Deriv token: set ✓**.

---

## Step 6 — Your first run (100% safe, paper mode)

This runs **3 cycles** on the Volatility 75 synthetic index, printing plain logs.
In paper mode **no orders are sent anywhere** — it just thinks out loud.

```bash
python main.py --symbol R_75 --cycles 3 --no-dashboard
```

You'll see the 20 agents vote, the consensus verdict, and — if they agree — a
line like `PAPER FIRED CALL R_75 stake=10.00` (pretend only).

Now try the **live dashboard** (prettier, runs until you stop it):
```bash
python main.py --symbol R_75
```
Press **Ctrl+C** to stop.

> `--symbol R_75` skips the market-scanner step, which saves AI calls. Drop it
> (`python main.py`) to let the scanners pick an asset — uses a bit more quota.

---

## Step 7 — How to read the dashboard

- **Top bar:** mode (PAPER), cycle number, current phase, focus symbol, balance,
  realized P/L, and ping.
- **Vote Board:** each of the 20 agents — ✓ approve, ✗ reject, ✖VETO block, ·
  abstain — with confidence and reasoning.
- **Consensus:** the final verdict and why (needs no vetoes **and** ≥85%
  weighted agreement **and** one clear direction).
- **Open Positions / LLM Health / Log:** live status panes.

If most cycles say **REJECTED**, that's normal and healthy — the swarm is
deliberately picky. It only trades on strong, unanimous-ish agreement.

---

## Step 8 — (Optional, later) Trading with virtual money on demo

Paper mode never talks to Deriv. To place orders on your **demo** account
(virtual money, but a realistic end-to-end test):

1. Make sure the token you saved is a **demo** token (login id starts with `VRT`).
2. Edit `.env` and change `TRADING_MODE=paper` to `TRADING_MODE=live`
   (or run `python main.py --mode live --symbol R_75`).
3. Because the token is demo, orders go to your **virtual** balance only.

Watch it for a good while on demo before you ever consider real money.

---

## ⚠️ Before you ever use real money

- Automated trading of synthetics/multipliers can **lose money fast**. Most
  retail bots lose over time. Treat anything you risk as money you can afford
  to lose entirely.
- Only a **real-money** token (login id `CR`/`MF`/…) with `TRADING_MODE=live`
  places real orders. That combination is the only one that can lose real money.
- Start tiny. The defaults risk ≤1% of balance per trade and stop for the day at
  −5% drawdown (see `config.py`), but **you** are responsible for what it does.
- This is software, not financial advice.

---

## Common hiccups

| Problem | Fix |
|---|---|
| `python: command not found` | Use `python3` instead (and `pip3`). |
| `No LLM provider has a usable API key` | Run `python configure.py keys` and add at least one. |
| `DERIV_API_TOKEN is empty` | Run `python configure.py token` (or `login`). |
| Can't connect / HTTP 520 | Check your internet; Deriv may block some VPNs/data-center IPs. |
| Hitting rate limits / `429` | Use `--symbol R_75` to cut AI calls, or add more provider keys. |
| PowerShell won't activate venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry. |
| Want to stop it | Press **Ctrl+C** in the terminal. |

---

## Cheat sheet

```bash
# one-time
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python configure.py                # enter keys + Deriv token

# every session
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python configure.py status         # confirm credentials
python main.py --symbol R_75       # run with dashboard (paper = safe)
#   Ctrl+C to stop
```
