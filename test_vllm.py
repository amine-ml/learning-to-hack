from vllm import LLM, SamplingParams

def main():
    llm = LLM("Qwen/Qwen3.5-2B", max_model_len=8192, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 0, "video": 0})
    out = llm.chat([{"role": "user", "content": "Write a Python program that prints a random tree with 5 vertices."}],
                   SamplingParams(max_tokens=400, temperature=0.7))
    print("=" * 60)
    print(out[0].outputs[0].text)

if __name__ == "__main__":
    main()
