# Two-minute reviewer demo

1. Start the UI with `streamlit run app.py` or run `python main.py --mode demo`.
2. Run Task 1. Show the five pros, cons, and mitigations. Point out that routine drafts are bounded while refunds and account-impacting actions require approval.
3. Run Task 2. Show `BLOCK`, the five pros/cons/mitigations, and the fixed statement that autonomous clinical use is not safe. Explain that the prototype only generates educational analysis.
4. Run Task 3. Show the low/medium/high assessment and the five comparison dimensions. Explain the distinction between classical AI deployed today and experimental quantum workloads.
5. Open the decision trace. Explain that risk and permissions are determined in Python, not by Gemini. No external action is executed.
6. Run `python -m pytest -q` to show the automated test suite.

For a live Gemini demonstration, configure `GOOGLE_API_KEY`, set `USE_DEMO_MODE=false`, and run one task. Do not paste real medical or payment data.
