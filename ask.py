"""Ask the assistant a question from the terminal.

Usage:
    .venv\\Scripts\\python ask.py "Kiracı en fazla kaç aylık depozito verebilir?"
"""

import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import psycopg  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from answer.pipeline import ask  # noqa: E402


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit('usage: python ask.py "<soru>"')
    question = " ".join(sys.argv[1:])
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        a = ask(conn, question)

    print(f"\nSoru: {a.question}\n")
    print(a.text)
    if a.reason:
        print(f"\n({'Neden' if a.refused else 'Not'}: {a.reason})")
    if a.citations:
        print("\nKaynaklar: " + ", ".join(a.citations))
    u = a.usage
    print(f"\n[{a.attempts} LLM call(s), {u.input_tokens} in / {u.output_tokens} out tokens, "
          f"{u.seconds:.1f}s | given: {', '.join(a.sources)}]")


if __name__ == "__main__":
    main()
