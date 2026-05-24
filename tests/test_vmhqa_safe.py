import ast
from pathlib import Path


def load_functions_from_file(path, names=None):
    """Parse the given Python file and return a dict with requested functions
    by compiling only imports and function definitions (avoids top-level side effects).
    """
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))

    new_body = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
            new_body.append(node)

    mod = ast.Module(body=new_body, type_ignores=[])
    code = compile(ast.fix_missing_locations(mod), filename=str(path), mode="exec")
    namespace = {}
    exec(code, namespace)

    if names is None:
        # return all functions found
        return {k: v for k, v in namespace.items() if callable(v)}
    return {name: namespace[name] for name in names if name in namespace}


def test_extract_answer_various():
    funcs = load_functions_from_file("benchmark/vmhqa.py", names=["extract_answer"]) 
    extract_answer = funcs["extract_answer"]

    assert extract_answer("2") == "2"
    assert extract_answer("Answer: A") == "1"
    assert extract_answer("<think>blah</think> Final answer: 3") == "3"
    assert extract_answer("i choose b") == "2"
    assert extract_answer("After analysis, I will pick 4.") == "4"


def test_build_questions_with_dict_options():
    funcs = load_functions_from_file("benchmark/vmhqa.py", names=["build_questions"]) 
    build_questions = funcs["build_questions"]

    items = [
        {
            "Question": "What is 1+1?",
            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
            "Answer": 2,
        }
    ]
    qs = build_questions(items)
    assert len(qs) == 1
    assert "Câu hỏi" in qs[0]["prompt"]
    assert qs[0]["true_answer"] == "2"
