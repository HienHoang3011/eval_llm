import json
import re
import subprocess
from pathlib import Path

from openai import OpenAI


MODEL_ID = "Qwen/Qwen3-4B"
MODEL_NAME = MODEL_ID.split("/")[-1]
PORT = 8000
BASE_URL = f"http://localhost:{PORT}/v1"
INPUT_FILE = Path("data/vmhqa_train_processed.json")
RESULT_DIR = Path("result")
ACCURACY_FILE = RESULT_DIR / f"{MODEL_NAME}_acc.md"
ANSWER_FILE = RESULT_DIR / f"{MODEL_NAME}_answer.txt"
SYSTEM_PROMPT = """
Bạn là một trợ lý AI thông minh.
Hãy đọc kỹ câu hỏi trắc nghiệm dưới đây và chọn đáp án đúng nhất.
Bạn CHỈ ĐƯỢC PHÉP trả lời duy nhất 1 ký tự số đại diện cho đáp án đúng: 1 (cho A), 2 (cho B), 3 (cho C), hoặc 4 (cho D).
Tuyệt đối KHÔNG giải thích hay viết thêm bất kỳ nội dung nào khác.
"""


def build_questions(items):
    questions = []
    for item in items:
        question_text = item.get("Question", item.get("question", ""))
        options = item.get("options", [])
        if isinstance(options, dict):
            options_text = "\n".join(f"{key}. {value}" for key, value in options.items())
        else:
            options_text = "\n".join(options)

        prompt = f"Câu hỏi: {question_text}\n{options_text}\n\nHãy chọn đáp án đúng."
        questions.append({
            "prompt": prompt,
            "true_answer": str(item.get("Answer", item.get("answer", ""))).strip(),
        })
    return questions


def extract_answer(answer):
    text = (answer or "").strip()
    if not text:
        return ""

    # If model exposes reasoning tags, prefer the post-reasoning segment.
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Prefer explicit final answer patterns near the end.
    tail = text[-240:]
    explicit = re.search(
        r"(?i)(?:đáp án|dap an|answer|final answer|ans)\s*(?:là|la|:|-)?\s*([1-4A-D])\b",
        tail,
    )
    if explicit:
        char = explicit.group(1).upper()
        return {"A": "1", "B": "2", "C": "3", "D": "4"}.get(char, char)

    # Best case: model ends with a single option token.
    ending = re.search(r"(?i)\b([1-4A-D])\b\s*[\).,:;!?]*\s*$", tail)
    if ending:
        char = ending.group(1).upper()
        return {"A": "1", "B": "2", "C": "3", "D": "4"}.get(char, char)

    # Fallback to last standalone digit in the tail.
    digits = re.findall(r"(?<!\d)([1-4])(?!\d)", tail)
    if digits:
        return digits[-1]

    # Last-resort fallback: last standalone A-D token in the tail.
    letters = re.findall(r"\b([A-Da-d])\b", tail)
    if letters:
        char = letters[-1].upper()
        return {"A": "1", "B": "2", "C": "3", "D": "4"}.get(char, "")

    return ""


def format_short_answer(answer, max_len=220):
    one_line = " ".join((answer or "").split())
    if len(one_line) <= max_len:
        return one_line
    return one_line[: max_len - 3] + "..."


def append_result(file_path, content):
    with file_path.open("a", encoding="utf-8") as file:
        file.write(content)


if not INPUT_FILE.exists():
    print(f"❌ Không tìm thấy file '{INPUT_FILE}'. Vui lòng tạo file trước khi chạy.")
    raise SystemExit(1)

with INPUT_FILE.open("r", encoding="utf-8") as file:
    questions = build_questions(json.load(file))

if not questions:
    print("❌ Không tìm thấy câu hỏi nào trong file.")
    raise SystemExit(1)

print(f">>> Đã tìm thấy {len(questions)} câu hỏi. Chuẩn bị khởi động hệ thống...")

command = [
    "vllm",
    "serve",
    MODEL_ID,
    "--port",
    str(PORT),
    "--gpu-memory-utilization",
    "0.9",
    "--max-model-len",
    "8192",
    "--trust-remote-code",
]

print(">>> Đang khởi động vLLM và theo dõi log...")
vllm_process = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)

try:
    server_ready = False
    for line in iter(vllm_process.stdout.readline, ""):
        print(line, end="")
        if "Application startup complete" in line or "Uvicorn running on" in line:
            server_ready = True
            print("\n✅ vLLM server đã sẵn sàng!")
            break
        if vllm_process.poll() is not None:
            break

    if not server_ready:
        print("❌ vLLM server khởi động thất bại hoặc bị dừng đột ngột.")
        raise SystemExit(1)

    print(f">>> Bắt đầu quá trình suy luận cho {len(questions)} câu hỏi...")
    client = OpenAI(base_url=BASE_URL, api_key="EMPTY")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ACCURACY_FILE.write_text(f"# Kết quả đánh giá Model: {MODEL_NAME}\n\n", encoding="utf-8")
    ANSWER_FILE.write_text(f"# Kết quả trả lời Model: {MODEL_NAME}\n\n", encoding="utf-8")

    correct_count = 0
    total_valid = 0

    for idx, q_dict in enumerate(questions, 1):
        print(f"-> Đang xử lý câu {idx}/{len(questions)}...")
        raw_prompt = q_dict["prompt"]
        true_ans = q_dict["true_answer"]

        try:
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": raw_prompt},
                ],
                max_tokens=512,
                temperature=0.1,
            )
            answer = response.choices[0].message.content.strip()
            extracted_ans = extract_answer(answer)

            is_correct = extracted_ans == true_ans
            correct_count += int(is_correct)
            total_valid += 1

            status = "✅ ĐÚNG" if is_correct else "❌ SAI"
            short_answer = format_short_answer(answer)
            print(f"===== Câu {idx} =====")
            print(f"Thực tế   : {true_ans}")
            print(f"Trích xuất: '{extracted_ans}' [{status}]")
            print(f"Mô hình   : {short_answer}")
            append_result(
                ANSWER_FILE,
                f"**Câu {idx}:**\n{raw_prompt}\n\n**Đáp án thực tế:** {true_ans}\n"
                f"**Mô hình trả lời:** {answer} (Trích xuất: {extracted_ans}) - {status}\n\n---\n\n"
            )
        except Exception as exc:
            print(f"❌ Lỗi khi xử lý câu {idx}: {exc}")
            append_result(
                ANSWER_FILE,
                f"**Câu {idx}:**\n{raw_prompt}\n\n**Mô hình trả lời:**\n❌ *Lỗi khi gọi API: {exc}*\n\n---\n\n"
            )

    if total_valid > 0:
        accuracy = (correct_count / total_valid) * 100
        print(f"\n>>> Độ chính xác (Accuracy): {accuracy:.2f}% ({correct_count}/{total_valid})")
        append_result(
            ACCURACY_FILE,
            f"\n\n## KẾT QUẢ TỔNG QUAN\n- Tổng số câu: {total_valid}\n- Số câu đúng: {correct_count}\n"
            f"- Độ chính xác (Accuracy): **{accuracy:.2f}%**\n"
        )
finally:
    print(">>> Đang tắt vLLM server...")
    vllm_process.terminate()
    vllm_process.wait()
    print(f"✅ Quá trình hoàn tất! Accuracy ở '{ACCURACY_FILE}', câu trả lời ở '{ANSWER_FILE}'")