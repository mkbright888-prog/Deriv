# Run it on your Android phone (beginner, paper mode)

No computer needed. You'll install **Termux** (a free terminal app that runs
Linux on Android), then run the swarm in **paper mode** — which only *analyses*
and never places a real order. 100% safe to learn with.

> ⏱️ ~20–30 minutes. Tip: turn your phone **sideways** and zoom the Termux font
> (pinch to zoom) so the text is easier to read.

---

## Step 1 — Install Termux (from F-Droid, NOT the Play Store)

The Play Store version is old and broken. Use F-Droid:

1. In Chrome, open <https://f-droid.org/> and tap **Download F-Droid**.
2. Open the downloaded `F-Droid.apk`. Android will ask to **allow installing
   unknown apps** — allow it, then install F-Droid.
3. Open **F-Droid**, let it update its list, search **Termux**, and install it.

Open **Termux**. You'll see a black screen with a prompt — that's your terminal.
You type commands and press Enter (the big key).

---

## Step 2 — Install everything (one paste)

Copy this **entire line**, long-press the Termux screen → **Paste**, press Enter.
Say **yes** (`y`) if asked. It installs Python, Git, the GitHub login tool, and
all the libraries (give it a few minutes):

```bash
pkg update -y && pkg upgrade -y && pkg install -y python git gh python-numpy python-pandas && pip install websockets httpx python-dotenv rich
```

> **How to paste in Termux:** long-press the screen → **Paste**. To copy from
> Chrome, long-press the text → Copy, then switch to Termux and paste.

---

## Step 3 — Log in to GitHub and download the code

Your project is a **private** repo, so your phone has to log in to GitHub once.

1. Start the login:
   ```bash
   gh auth login
   ```
   Answer the prompts with the arrow keys + Enter:
   - *Where do you use GitHub?* → **GitHub.com**
   - *Preferred protocol?* → **HTTPS**
   - *Authenticate Git with your GitHub credentials?* → **Yes**
   - *How would you like to authenticate?* → **Login with a web browser**
   - It shows a **one-time code** (e.g. `ABCD-1234`). Note it, press Enter.
2. Open <https://github.com/login/device> in Chrome, type that code, and
   approve. (Sign into your GitHub account if asked.)
3. Back in Termux you'll see *“Logged in”*. Now download the code:
   ```bash
   gh repo clone mkbright888-prog/Deriv && cd Deriv
   ```
   The clone lands on the correct branch automatically.
4. Confirm the files are there:
   ```bash
   ls
   ```
   You should see `main.py`, `configure.py`, and others.

> Already have the files and just want to (re)install the libraries? From inside
> the `Deriv` folder you can run `bash setup-termux.sh` — it does Step 2 for you
> and checks everything imported correctly.

---

## Step 4 — Get a free AI key (Groq is easiest)

1. Switch to Chrome, open <https://console.groq.com/keys>, sign in, create a key,
   and **copy** it. (Optional extras: Gemini — aistudio.google.com/app/apikey;
   Nvidia — build.nvidia.com. One is enough to start.)
2. Back in Termux:
   ```bash
   python configure.py
   ```
3. Type `5` (Enter LLM API keys), press Enter. When it asks for `GROQ_API_KEY`,
   **long-press → Paste**, press Enter. Press Enter to skip the others.

---

## Step 5 — Connect your Deriv demo account

1. In Chrome, open <https://deriv.com> and sign up (you get a free **demo**
   account with virtual money automatically).
2. Open <https://app.deriv.com/account/api-token>.
3. At the top-left account switcher, pick your **Demo / Virtual** account.
4. Create a token: tick **Read** and **Trade**, name it `swarm`, tap **Create**,
   and **copy** the token.
5. Back in Termux:
   ```bash
   python configure.py token
   ```
   Long-press → Paste the token, press Enter.

Check everything is ready:
```bash
python configure.py status
```
You want **LLM providers: ≥1** and **Deriv token: set ✓**.

> We skip the fancy "Sign in with Deriv" OAuth on a phone — pasting a token is
> simpler and does the same job.

---

## Step 6 — Run it safely (paper mode)

On a phone, use `--no-dashboard` — plain scrolling text is far easier to read
than the full dashboard. This runs 5 cycles on Volatility 75, then stops:

```bash
python main.py --symbol R_75 --cycles 5 --no-dashboard
```

Watch the 20 agents vote and the consensus decide. If they agree you'll see a
pretend `PAPER FIRED ...` line — **no real order is placed**. Most cycles saying
**REJECTED** is normal; the swarm is deliberately picky.

To keep it running continuously (instead of 5 cycles), drop `--cycles`:
```bash
python main.py --symbol R_75 --no-dashboard
```
Stop it anytime: press the **volume-down** key **+ C** together (that's Ctrl+C
in Termux), or just close the app.

Want to try the live dashboard despite the small screen?
```bash
python main.py --symbol R_75
```
(Sideways + small font helps. Ctrl+C to exit.)

---

## Coming back later

Each time you reopen Termux:
```bash
cd Deriv
python configure.py status          # confirm it's still set up
python main.py --symbol R_75 --no-dashboard
```

---

## Keep it safe

- **Paper mode (the default) never sends orders anywhere** — learn here freely.
- Only a **real-money** Deriv token with `TRADING_MODE=live` can lose real money.
  Stay on paper, then demo, for a long time first.
- Free AI keys have limits; `--symbol R_75` keeps usage low. If you see `429`
  (rate limit), wait a bit or add another provider key.
- This is software for learning, **not financial advice**. Synthetics can lose
  money quickly.

---

## If you get stuck

| Problem | Fix |
|---|---|
| `pkg: command not found` | You're not in Termux — open the Termux app. |
| numpy/pandas errors on install | Run `pkg install -y python-numpy python-pandas` (not pip). |
| `No LLM provider has a usable API key` | `python configure.py keys` and paste at least one key. |
| `DERIV_API_TOKEN is empty` | `python configure.py token` and paste your demo token. |
| Can't paste | Long-press the Termux screen → Paste. |
| How do I stop it? | Volume-down + C, or close Termux. |
| Phone sleeps / stops it | Run `termux-wake-lock` before starting (keeps it awake while plugged in). |
