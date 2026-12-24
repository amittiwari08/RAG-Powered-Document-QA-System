FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app
USER app
ENV PATH=/home/app/.local/bin:$PATH
WORKDIR /home/app/src

COPY --chown=app requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=app . .

EXPOSE 7860
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
