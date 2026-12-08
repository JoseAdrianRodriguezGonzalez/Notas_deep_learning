import torch 
from transformers import AutoTokenizer,AutoModelForCausalLM 
model_id="Qwen/Qwen2.5-0.5B-Instruct"
device="cuda" if torch.cuda.is_available() else "cpu"
dtype= torch.float32 if device=="cpu" else torch.float16 
tokenizer=AutoTokenizer.from_pretrained(model_id)
model=AutoModelForCausalLM.from_pretrained(model_id,dtype=dtype).to(device)
model.eval() 
system_prompt="""
Eres un profesor de inteligencia artificial responde siempre en español de forma clara y breve

Contexto: 
El usuario es un estudiante de redes neuronales. CNN, RNN, LSTM y transformers
"""
messages=[
    {"role":"system","content":system_prompt}
]
while True:
    pregunta = input("Esribe una pregutna").strip()
    if pregunta.lower()=="salir":
        break
    if not pregunta:
        continue
    messages.append(
        {
            "role":"user",
            "content":pregunta
        }
    )
    inputs=tokenizer.apply_chat_template(messages,
                                         tokenize=True,
                                         add_generation_prompt=True,
                                         return_dict=True,
                                         return_tensors="pt").to(device)
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=150,do_sample=False,pad_token_id=tokenizer.eos_token_id)
    new_tokens=output[0,inputs["input_ids"].shape[1]:]
    respuesta=tokenizer.decode(new_tokens,skip_special_tokens=True)
    print(f"\nSML: {respuesta}")
    messages.append({
        "role":"assistant",
        "user":respuesta
    })
