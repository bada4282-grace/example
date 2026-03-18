import csv
import html
import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI


# 변경 이유: CSV 파일의 실제 위치에 맞게 경로를 수정해 FileNotFoundError를 방지한다.


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "예제1.csv"
OUTPUT_HTML = Path("review.html")


def load_env() -> None:
    """실행 시 .env 파일을 로드해 OpenAI 키 등 환경변수를 적용한다."""
    load_dotenv()


def load_rows(csv_file: Path) -> List[Dict[str, str]]:
    """CSV에서 필요한 컬럼만 추출하고 결측값을 안전하게 처리한다.

    첫 번째 라인은 설명용 문구(메타데이터)이고, 두 번째 라인이 실제 헤더이므로
    DictReader가 두 번째 라인을 헤더로 사용하도록 첫 줄을 명시적으로 건너뛴다.
    """
    target_cols: List[str] = ["회사명", "국가", "담당자", "직책", "관심품목", "이메일", "비고"]
    rows: List[Dict[str, str]] = []

    if not csv_file.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_file}")

    with csv_file.open("r", encoding="utf-8-sig", newline="") as file:
        # 첫 줄은 "■ 예제1 – ..." 형태의 안내 문구이므로 헤더로 사용하지 않기 위해 스킵한다.
        first_line = file.readline()
        if not first_line:
            return rows

        reader = csv.DictReader(file)
        header_map: Dict[str, str] = {name.strip(): name for name in (reader.fieldnames or [])}

        missing = [column for column in target_cols if column not in header_map]
        if missing:
            print(f"[경고] CSV에 다음 컬럼이 없습니다: {', '.join(missing)}")

        for raw in reader:
            cleaned: Dict[str, str] = {}
            for column in target_cols:
                original_key: Optional[str] = header_map.get(column)
                value: Optional[str] = raw.get(original_key, "") if original_key else ""
                cleaned[column] = (value or "").strip()
            rows.append(cleaned)

    return rows


def build_email_body_template(row: Dict[str, str]) -> str:
    """OpenAI 사용이 불가한 경우 기본 템플릿으로 이메일 본문을 생성한다."""
    company = row.get("회사명", "")
    country = row.get("국가", "")
    person = row.get("담당자", "")
    title = row.get("직책", "")
    interest = row.get("관심품목", "")
    note = row.get("비고", "")

    recipient_name = person or "담당자님"
    if title and not person:
        recipient_display = f"{title} 귀하"
    elif title and person:
        recipient_display = f"{recipient_name} {title} 귀하"
    else:
        recipient_display = f"{recipient_name} 귀하"

    country_phrase = f"{country}에 위치한 " if country else ""
    company_phrase = f"{country_phrase}{company} " if company else ""
    interest_phrase = f"{interest} 관련하여 " if interest else "협업 가능성을 논의드리고자 "
    extra_note = f"\n\n추가로, {note}" if note else ""

    body = f"""안녕하세요, {recipient_display}.

저는 귀사와의 비즈니스 협업 기회를 모색하고 있는 파트너사 담당자입니다.

{company_phrase}귀사의 사업과 니즈를 검토하던 중, 귀사가 {interest_phrase}관심을 가지고 계신 것으로 파악하여 연락드립니다.

당사는 품질·납기·가격 경쟁력을 모두 고려한 솔루션을 제공하고 있으며, 귀사의 요구사항에 맞춘 커스터마이징도 가능합니다.
만약 가능하시다면, 간단한 온라인 미팅을 통해 귀사의 현재 상황과 향후 계획을 듣고, 저희가 제안드릴 수 있는 구체적인 방안을 공유드리고 싶습니다.{extra_note}

회의 가능하신 날짜와 시간대를 몇 가지 알려주시면, 일정에 맞춰 회의 링크를 전달드리겠습니다.

검토해 주셔서 감사합니다.

감사합니다.
"""
    return body.strip()


def create_openai_client() -> Optional[OpenAI]:
    """환경변수에서 API 키를 읽어 OpenAI 클라이언트를 생성한다."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[정보] OPENAI_API_KEY 환경변수를 찾을 수 없어 템플릿 모드로 동작합니다.")
        return None
    client = OpenAI(api_key=api_key)
    return client


def build_email_body_openai(client: OpenAI, row: Dict[str, str]) -> str:
    """OpenAI 모델을 활용해 바이어 정보 기반의 자연스럽고 카드마다 다른 영업 이메일 본문을 생성한다."""
    company = row.get("회사명", "")
    country = row.get("국가", "")
    person = row.get("담당자", "")
    title = row.get("직책", "")
    interest = row.get("관심품목", "")
    note = row.get("비고", "")

    system_prompt = (
        "당신은 20년 차 B2B 영업 담당자입니다. 바이어 정보를 기반으로 한국어 영업 이메일을 작성합니다. "
        "각 이메일은 서로 다른 사람에게 보내는 실제 메일처럼, 문장 구조와 표현이 서로 다르게 느껴져야 합니다. "
        "회사명, 국가, 담당자 이름과 직책, 관심품목, 비고를 적극적으로 활용하여 내용에 녹여 주세요. "
        "너무 포멀한 관공서 문체보다는, 예의를 갖춘 자연스러운 비즈니스 한국어를 사용하세요. "
        "제목은 포함하지 말고, 이메일 본문만 작성하세요."
    )

    user_prompt = (
        "다음 바이어 정보를 기반으로 한국어 영업 이메일 본문을 작성해 주세요.\n\n"
        f"- 회사명: {company}\n"
        f"- 국가: {country}\n"
        f"- 담당자: {person}\n"
        f"- 직책: {title}\n"
        f"- 관심품목: {interest}\n"
        f"- 비고: {note}\n\n"
        "작성 가이드:\n"
        "1) 첫 문단에서 담당자를 이름과 직책을 활용해 자연스럽게 호칭하며 인사합니다.\n"
        "2) 두 번째 단락에서 해당 회사와 국가, 관심품목(또는 비고에 언급된 사항)이 왜 우리와 잘 맞는지 짧게 설명합니다.\n"
        "3) 다음 단락에서 우리 회사가 제공할 수 있는 솔루션/가치를 2~3문장 정도로 소개합니다.\n"
        "4) 마지막 단락에서 온라인 미팅이나 추가 논의를 제안하되, 표현과 문장 구조는 매번 조금씩 다르게 만들어 주세요.\n"
        "5) 전체 길이는 3~5개의 단락, 10문장 이내로 유지해 주세요.\n"
        "6) 동일한 템플릿 문장을 반복 사용하지 말고, 이 바이어에게 맞게 살짝씩 변주해 주세요.\n"
    )

    try:
        completion = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
        )
        text_parts: List[str] = []
        for part in completion.output[0].content:
            if getattr(part, "type", "") == "output_text":
                text_parts.append(part.text)
        generated = "\n".join(text_parts).strip()
        if not generated:
            return build_email_body_template(row)
        return generated
    except Exception as exc:
        print(f"[경고] OpenAI 호출 실패, 템플릿으로 대체합니다: {exc}")
        return build_email_body_template(row)


def build_html(records: List[Dict[str, str]]) -> str:
    """생성된 이메일 본문 리스트를 카드 UI 형태의 review.html로 렌더링한다."""
    cards_html: List[str] = []

    for index, record in enumerate(records, start=1):
        email_body = record["email_body"]
        email_html = html.escape(email_body).replace("\n", "<br>")

        card_id = f"email-body-{index}"
        company = record.get("회사명", "")
        country = record.get("국가", "")
        person = record.get("담당자", "")
        title = record.get("직책", "")
        interest = record.get("관심품목", "")
        email_addr = record.get("이메일", "")

        meta_top = " / ".join([part for part in [company, country, interest] if part])
        meta_bottom = " / ".join([part for part in [person, title] if part])

        card_html = f"""
        <article class="card">
          <header class="card-header">
            <div class="card-email">{email_addr or "이메일 주소 없음"}</div>
            <div class="card-meta-top">{meta_top or "정보 없음"}</div>
            <div class="card-meta-bottom">{meta_bottom}</div>
          </header>
          <section class="card-body">
            <div id="{card_id}" class="email-body" aria-label="이메일 본문" contenteditable="true">
              {email_html}
            </div>
          </section>
          <footer class="card-footer">
            <button class="copy-btn" data-target="{card_id}" onclick="copyEmail(this)">
              복사하기
            </button>
          </footer>
        </article>
        """
        cards_html.append(card_html)

    cards_joined = "\n".join(cards_html)

    html_doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <title>맞춤형 영업 이메일 리뷰</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root {{
      --bg: #0f172a;
      --bg-elevated: #020617;
      --card-bg: #020617;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.15);
      --accent-strong: #0ea5e9;
      --border-subtle: rgba(148, 163, 184, 0.25);
      --text-main: #e5e7eb;
      --text-muted: #9ca3af;
      --text-soft: #6b7280;
      --radius-lg: 18px;
      --radius-md: 999px;
      --shadow-soft: 0 18px 40px rgba(15, 23, 42, 0.85);
      --shadow-subtle: 0 1px 0 rgba(148, 163, 184, 0.25);
      --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "SF Pro Text",
                   "Segoe UI", sans-serif;
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      min-height: 100vh;
      padding: 32px 20px 40px;
      font-family: var(--font-sans);
      background: radial-gradient(circle at top left, #1d283a 0, #020617 45%, #000 100%);
      color: var(--text-main);
    }}

    .page {{
      max-width: 1120px;
      margin: 0 auto;
    }}

    .page-header {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      margin-bottom: 28px;
    }}

    .page-title-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }}

    h1 {{
      margin: 0;
      font-size: clamp(24px, 2.1vw, 30px);
      letter-spacing: -0.03em;
      display: flex;
      align-items: center;
      gap: 10px;
    }}

    .pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 4px 12px;
      border-radius: var(--radius-md);
      background: rgba(15, 23, 42, 0.8);
      border: 1px solid rgba(148, 163, 184, 0.35);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.18em;
      color: var(--text-soft);
    }}

    .pill-dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--accent-strong);
      box-shadow: 0 0 0 6px rgba(56, 189, 248, 0.35);
    }}

    .page-subtitle {{
      margin: 0;
      max-width: 640px;
      font-size: 13px;
      color: var(--text-soft);
      line-height: 1.55;
    }}

    .page-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 6px;
      font-size: 11px;
      color: var(--text-muted);
    }}

    .page-meta span {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: var(--radius-md);
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(15, 23, 42, 0.9);
      box-shadow: var(--shadow-subtle);
    }}

    .page-meta span::before {{
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: rgba(148, 163, 184, 0.8);
    }}

    .page-meta span.accent::before {{
      background: var(--accent-strong);
    }}

    .cards-wrapper {{
      background: radial-gradient(circle at top left, rgba(56, 189, 248, 0.07), transparent 55%),
                  radial-gradient(circle at top right, rgba(99, 102, 241, 0.06), transparent 55%),
                  rgba(15, 23, 42, 0.95);
      border-radius: 24px;
      border: 1px solid rgba(148, 163, 184, 0.25);
      box-shadow: var(--shadow-soft);
      padding: 18px 18px 10px;
      backdrop-filter: blur(18px);
    }}

    .cards-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
      font-size: 12px;
      color: var(--text-soft);
    }}

    .cards-count {{
      font-variant-numeric: tabular-nums;
      font-size: 13px;
      color: var(--text-muted);
    }}

    .cards-count strong {{
      color: var(--accent-strong);
      font-weight: 600;
    }}

    .cards-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
    }}

    .card {{
      background: radial-gradient(circle at top, rgba(56, 189, 248, 0.12), transparent 55%),
                  rgba(15, 23, 42, 0.98);
      border-radius: var(--radius-lg);
      border: 1px solid var(--border-subtle);
      box-shadow: 0 12px 26px rgba(15, 23, 42, 0.9);
      padding: 13px 13px 11px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      position: relative;
      overflow: hidden;
    }}

    .card::before {{
      content: "";
      position: absolute;
      inset: 0;
      border-radius: inherit;
      border: 1px solid rgba(148, 163, 184, 0.16);
      pointer-events: none;
    }}

    .card-header {{
      display: flex;
      flex-direction: column;
      gap: 4px;
      padding-bottom: 4px;
      border-bottom: 1px dashed rgba(148, 163, 184, 0.3);
    }}

    .card-email {{
      font-size: 12px;
      color: #f9fafb;
      font-weight: 600;
      margin-bottom: 2px;
      word-break: break-all;
    }}

    .card-meta-top {{
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 500;
    }}

    .card-meta-bottom {{
      font-size: 11px;
      color: var(--text-soft);
    }}

    .card-body {{
      margin-top: 2px;
      flex: 1;
      position: relative;
      overflow: hidden;
      border-radius: 10px;
      background: rgba(15, 23, 42, 0.9);
      border: 1px solid rgba(15, 23, 42, 1);
    }}

    .email-body {{
      max-height: 240px;
      padding: 9px 10px 10px;
      font-size: 12px;
      line-height: 1.5;
      color: var(--text-main);
      overflow: auto;
      white-space: pre-wrap;
      scrollbar-width: thin;
      scrollbar-color: rgba(148, 163, 184, 0.6) transparent;
    }}

    .email-body::-webkit-scrollbar {{
      width: 6px;
    }}

    .email-body::-webkit-scrollbar-track {{
      background: transparent;
    }}

    .email-body::-webkit-scrollbar-thumb {{
      background: rgba(148, 163, 184, 0.7);
      border-radius: 999px;
    }}

    .card-footer {{
      display: flex;
      justify-content: flex-end;
      margin-top: 2px;
    }}

    .copy-btn {{
      position: relative;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      min-width: 88px;
      padding: 6px 14px;
      border-radius: 999px;
      border: 1px solid rgba(56, 189, 248, 0.7);
      background: radial-gradient(circle at top, rgba(56, 189, 248, 0.22), rgba(56, 189, 248, 0.12));
      color: #f9fafb;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      cursor: pointer;
      box-shadow: 0 10px 22px rgba(56, 189, 248, 0.28);
      transition:
        transform 0.12s ease,
        box-shadow 0.12s ease,
        background 0.12s ease,
        border-color 0.12s ease,
        color 0.12s ease,
        opacity 0.12s ease;
    }}

    .copy-btn[disabled] {{
      opacity: 0.7;
      cursor: default;
      box-shadow: none;
      transform: none;
    }}

    @media (max-width: 720px) {{
      body {{
        padding: 22px 14px 28px;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="page-header">
      <div class="page-title-row">
        <h1>
          맞춤형 영업 이메일 리뷰
          <span class="pill">
            <span class="pill-dot"></span>
            GENERATED WITH OPENAI
          </span>
        </h1>
      </div>
      <p class="page-subtitle">
        CSV에서 추출한 바이어 정보를 기반으로 OpenAI 모델이 자동 생성한 영업 이메일입니다.
        카드 안의 본문은 직접 수정할 수 있으며, 수정한 내용 기준으로 <strong>복사하기</strong> 버튼이 메일 본문만 정확하게 복사됩니다.
      </p>
      <div class="page-meta">
        <span class="accent">OpenAI 기반 자동 생성</span>
        <span>클립보드 복사 지원</span>
        <span>반응형 카드 레이아웃</span>
      </div>
    </header>

    <section class="cards-wrapper" aria-label="생성된 이메일 목록">
      <div class="cards-header">
        <div class="cards-count">
          <strong>{len(records)}</strong>개의 이메일이 생성되었습니다.
        </div>
        <div style="font-size: 11px; color: var(--text-soft);">
          카드 우측 하단의 &ldquo;복사하기&rdquo; 버튼을 눌러 메일 본문만 복사할 수 있습니다.
        </div>
      </div>
      <div class="cards-grid">
        {cards_joined}
      </div>
    </section>
  </main>

  <script>
    function copyEmail(buttonEl) {{
      try {{
        var targetId = buttonEl.getAttribute("data-target");
        var bodyEl = document.getElementById(targetId);
        if (!bodyEl) return;

        var text = bodyEl.innerText;

        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(text).then(function() {{
            giveCopyFeedback(buttonEl);
          }}).catch(function(error) {{
            console.error("Clipboard API 오류:", error);
            fallbackCopy(text, buttonEl);
          }});
        }} else {{
          fallbackCopy(text, buttonEl);
        }}
      }} catch (error) {{
        console.error("복사 처리 중 오류:", error);
      }}
    }}

    function fallbackCopy(text, buttonEl) {{
      var textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      try {{
        document.execCommand("copy");
        giveCopyFeedback(buttonEl);
      }} catch (error) {{
        console.error("execCommand 복사 실패:", error);
      }} finally {{
        document.body.removeChild(textarea);
      }}
    }}

    function giveCopyFeedback(buttonEl) {{
      var original = buttonEl.textContent;
      buttonEl.textContent = "Copied!";
      buttonEl.disabled = true;
      setTimeout(function() {{
        buttonEl.textContent = original;
        buttonEl.disabled = false;
      }}, 1400);
    }}
  </script>
</body>
</html>
"""
    return html_doc


def main() -> None:
    """CSV를 읽어 OpenAI로 이메일을 생성하고 review.html을 만든다."""
    load_env()
    print(f"CSV 로드 중: {CSV_PATH}")
    rows = load_rows(CSV_PATH)

    if not rows:
        print("CSV에 유효한 데이터가 없습니다.")
        return

    client = create_openai_client()

    records: List[Dict[str, str]] = []
    for row in rows:
        if client is not None:
            body = build_email_body_openai(client, row)
        else:
            body = build_email_body_template(row)
        enriched = dict(row)
        enriched["email_body"] = body
        records.append(enriched)

    html_content = build_html(records)

    with OUTPUT_HTML.open("w", encoding="utf-8") as file:
        file.write(html_content)

    print(f"완료: {OUTPUT_HTML.resolve()} 에 HTML 리뷰 파일이 생성되었습니다.")


if __name__ == "__main__":
    main()

