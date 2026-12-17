import requests
from services.config.workout_config import PROMPT


class LLMCoach:
    def __init__(self, gemini_api_key: str = ""):
        self.gemini_api_key = (gemini_api_key or "").strip()
        self.history = []
        self.system_prompt = PROMPT

    def give_feedback(self, event, issue):
        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        prompt = f"Event: {event}"
        if issue:
            prompt += f" Form Issue: {issue}"

        contents = []
        for msg in self.history[-10:]:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 80},
        }

        last_err = None
        for model_name in ("gemini-2.5-flash", "gemini-2.0-flash"):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={self.gemini_api_key}"
            )
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                self.history.append({"role": "user", "content": prompt})
                self.history.append({"role": "assistant", "content": text})
                return text
            last_err = RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:200]}")

        raise last_err
