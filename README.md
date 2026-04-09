# llamaIndex sample apps

This workspace contains several LlamaIndex demos and Streamlit apps.

## Environment variables

Create a local `.env` file or set these variables in your shell before running the demos:

- `GROQ_API_KEY`
- `PHOENIX_API_KEY` (only needed for trace/export demos)

You can start the Streamlit apps from the `projects/` folder with:

```bash
streamlit run job_application_optimizer.py
streamlit run lesson_plan_generator.py
streamlit run multi_turn_document_qna_system.py
```
