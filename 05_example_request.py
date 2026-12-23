"""Send one short, made-up conversation to the running llama-server and save request + response."""
import json
import time
import urllib.request

from common import build_messages, parse_note

# Written for this demo; not from the dataset and not a real patient.
DIALOGUE = """[doctor] hi, what brings you in today?
[patient] i've had this cough for about ten days now, and it's keeping me up at night.
[doctor] any fever, or shortness of breath?
[patient] no fever. i'm not short of breath, it's just annoying. a bit of yellow phlegm.
[doctor] okay. any medical problems, any medicines you take?
[patient] i have high blood pressure, i take lisinopril ten milligrams every day. and i'm allergic to penicillin.
[doctor] do you smoke?
[patient] no, never.
[doctor] your lungs sound clear, and your oxygen is ninety eight percent. i think this is acute bronchitis, most likely viral, so antibiotics won't help.
[patient] okay, that makes sense.
[doctor] drink plenty of fluids, and you can use honey for the cough. lisinopril can sometimes cause a dry cough, but yours has phlegm, so keep taking it for now. if you're not better in two weeks, or you get a fever, come back and we'll do a chest x-ray.
[patient] sounds good, thank you."""

# Same decoding as the evaluation: greedy, repetition penalty 1.1 over the whole context.
request = {"messages": build_messages(DIALOGUE), "temperature": 0, "max_tokens": 1024,
           "repeat_penalty": 1.1, "repeat_last_n": 8192}
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(request).encode(),
                             {"Content-Type": "application/json"})
start = time.time()
with urllib.request.urlopen(req, timeout=600) as resp:
    response = json.load(resp)
content = response["choices"][0]["message"]["content"]

print("CONVERSATION\n" + DIALOGUE)
print("\nRAW RESPONSE\n" + content)
print("\nvalid five-field JSON:", parse_note(content) is not None)
print("seconds:", round(time.time() - start, 1), "| tokens:", response["usage"])
with open("results/example_request_response.json", "w", encoding="utf-8") as f:
    json.dump({"request": request, "response": response}, f, indent=2, ensure_ascii=False)
