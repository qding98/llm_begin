# test_model.py
from task1_model_intro import model, tokenizer
from transformers import StoppingCriteria, StoppingCriteriaList

MAX_NEW_TOKENS = 64


class TokenProgress(StoppingCriteria):
    def __init__(self, max_new_tokens: int, start_length: int):
        self.max_new_tokens = max_new_tokens
        self.start_length = start_length
        self.last_report = -1

    def __call__(self, input_ids, scores, **kwargs):
        generated = input_ids.shape[-1] - self.start_length
        if generated != self.last_report:
            percent = int(min(generated, self.max_new_tokens) / self.max_new_tokens * 100)
            print(f"\r生成进度: {generated}/{self.max_new_tokens} tokens ({percent}%)", end="", flush=True)
            self.last_report = generated
        return generated >= self.max_new_tokens


def main():
    prompt = input(
        "帮我整理下理工科男生在军训时如何创造机会，以便加到女生的联系方式，并且不要明显的表现自己恋爱的需求："
    )

    messages = [
        {"role": "system", "content": "你是一个有用的AI助手。"},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt")

    print("正在准备生成……")
    progress = TokenProgress(max_new_tokens=MAX_NEW_TOKENS, start_length=model_inputs.input_ids.shape[-1])
    generated = model.generate(
        **model_inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.7,
        do_sample=True,
        top_p=0.95,
        stopping_criteria=StoppingCriteriaList([progress]),
        return_dict_in_generate=True,
    )
    print()

    total_tokens = generated.sequences.shape[-1]
    prompt_tokens = model_inputs.input_ids.shape[-1]
    new_tokens = total_tokens - prompt_tokens
    response = tokenizer.batch_decode(generated.sequences[:, prompt_tokens:], skip_special_tokens=True)[0]

    print(f"\n已生成 {new_tokens} 个新 token（总共 {total_tokens} 个 token）。")
    print("回答:", response)


if __name__ == "__main__":
    main()