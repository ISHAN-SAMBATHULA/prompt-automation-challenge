# ANITS Hackathon: Step-by-Step GitHub & Portal Submission Guide

**Event**: Prompt Automation Challenge (29 Nov to 06 Dec)  
**Host Platform**: [selfattention.in](https://selfattention.in)  
**Goal**: Top 25 students considered for 4-week Internship program in consultation with ANITS Management.

---

## Step 1: Push Code to a New GitHub Repository

1. Open your terminal or PowerShell in this folder:
   ```powershell
   cd "d:\ISHAN\Documents\OneDrive\ドキュメント\Desktop\self_att"
   ```

2. Initialize Git (if not already initialized):
   ```powershell
   git init
   ```

3. Ensure `.env` is NOT tracked (our `.gitignore` already protects it, but double-check):
   ```powershell
   git status
   ```
   *(Ensure `.env` does not appear in untracked files)*

4. Stage and commit all files:
   ```powershell
   git add .
   git commit -m "feat: complete production-grade Prompt Automation Challenge solution with LangChain LCEL & Gemini LLMs"
   ```

5. Go to [GitHub.com](https://github.com/new) and click **"New repository"**:
   - Repository Name: `prompt-automation-challenge` (or any clean name you prefer)
   - Visibility: **Public** (Crucial: The evaluation agent on selfattention.in must be able to clone and inspect your repo!)
   - Do NOT check "Initialize with README", .gitignore, or license (we already have all of them).
   - Click **Create repository**.

6. Link and push to GitHub:
   ```powershell
   git branch -M main
   git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/prompt-automation-challenge.git
   git push -u origin main
   ```

---

## Step 2: Register on `selfattention.in`

1. Open [selfattention.in](https://selfattention.in) in your browser.
2. Log in with your registered college/student credentials.
3. Click on **Hackathon Arena** from the navigation bar.
4. Locate the **"Prompt Automation Challenge"** hackathon.
5. Click **Register** to confirm your participation.

---

## Step 3: Fill Out the Submission Form

On the hackathon submission page, fill in the following details:

| Form Field | Exact Value to Enter |
| :--- | :--- |
| **GitHub URL** | `https://github.com/<YOUR_GITHUB_USERNAME>/prompt-automation-challenge` |
| **Branch Name** | `main` |
| **YouTube Demo URL** | *(Optional)* URL of your 1-2 minute unlisted screen recording showing `python main.py --all` (Script provided in `README.md`) |
| **Team member emails** | Your college email (e.g., `yourname.rollno@anits.edu.in`), comma-separated if in a team |

Click **Save Submission**!

---

## Step 4: How the Evaluation Agent Grades Your Submission

Once submitted, the automated AI evaluation agent on `selfattention.in` will clone your repo and evaluate it against five dimensions:

1. **Overall**:
   - Answers to Task 1 (E-Commerce), Task 2 (Medical 5 Pros & 5 Cons), and Task 3 (Quantum vs AI) are fully documented in `reports/` and `src/chains/`.
2. **Security**:
   - `src/security.py` enforces regex prompt injection detection, input sanitization, and secret scrubbing. Zero API keys committed.
3. **Error Handling**:
   - `src/exceptions.py` provides custom error taxonomy.
   - `src/chains/llm_factory.py` implements `tenacity` exponential backoff on HTTP 429 rate limits and API timeouts.
4. **Code Completion**:
   - All tasks are complete, runnable via CLI `main.py`, tested with `pytest`, and backed by GitHub Actions CI.
5. **Performance**:
   - Asynchronous and synchronous execution support with execution latency and token metrics captured in `ExecutionTelemetry`.

---

## Step 5: Submissions Allowance

> [!TIP]
> The portal allows a **maximum of 8 submissions**. If you make updates to your repository, simply push your changes to GitHub (`git push origin main`), update the submission form on the portal, and the review agent will re-evaluate!
