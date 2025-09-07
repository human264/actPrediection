# ==================================================================================================
# [테이블/스키마 변경 시 체크리스트 — 적용 순서]
# 1) 학습 원본 테이블(예: public.my_text_table) 바꿀 때
#    - load_df() 의 SQL: FROM 테이블명, SELECT 컬럼명(code10, title, description, notes, category) 수정
#    - TEXT_COLS, LABEL_COL 상수도 새 컬럼명에 맞게 수정
# 2) 코드 룰 매핑 테이블(예: public.code_map) 바꿀 때
#    - tier1_from_rules() 의 SQL: 테이블명/컬럼명(main7, sub3, tier1) 수정
#    - parse_code(): 10자리(7+3) 규칙이 다르면 여기 로직을 수정
# 3) 2차 후보군 테이블(예: public.tier2_candidates) 바꿀 때
#    - load_tier2_candidates() 의 SQL: 테이블명/컬럼명(tier1, candidate_cd, name, description) 수정
# 4) (선택) 태그 규칙 변경([TITLE]/[DESC]/[NOTE] 등)
#    - build_tagged_doc() 에서 태그 문자열과 결합 순서를 수정
# 5) (선택) TF-IDF/전처리 정책 조정
#    - build_tfidf_for_docs(), _ranker 의 ngram/min_df/max_df 등 변경
# 6) DB 접속 정보/스키마 경로 변경
#    - DB_URL 수정(드라이버/호스트/스키마), 필요 시 load_df() 의 schema 명도 조정
# 7) 변경 후 절차
#    - 서버 재시작 → POST /train 으로 학습 → POST /predict 로 확인
# ==================================================================================================

import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import List, Optional
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text as sql_text

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from xgboost import XGBClassifier


# ========= [STEP-6] 환경설정: DB 접속/아티팩트 경로 =========
# - 다른 DB 로 바꾸면 DSN(DB_URL)만 변경해도 동작합니다.
DB_URL = os.getenv("DB_URL", "postgresql+psycopg2://myuser:mypass@localhost:5432/mydb")
ART_DIR = os.getenv("ARTIFACT_DIR", "./artifacts")
os.makedirs(ART_DIR, exist_ok=True)

PATHS = {
    "classes": os.path.join(ART_DIR, "label_classes.json"),
    "tfidf_xgb": os.path.join(ART_DIR, "tfidf_xgb.joblib"),
    "xgb": os.path.join(ART_DIR, "xgb_model.joblib"),
}

# ========= [STEP-1] 학습 원본 컬럼명 지정 =========
# - 테이블을 바꿀 때, 이 상수도 새 컬럼명으로 함께 바꾸세요.
TEXT_COLS = ["title", "description", "notes"]  # (문서 텍스트로 합칠 컬럼들)
LABEL_COL  = "category"                        # (라벨 컬럼)

engine = create_engine(DB_URL)
model_lock = Lock()


# ========= 유틸 =========
def load_df() -> pd.DataFrame:
    """
    [STEP-1] 학습 원본 테이블/컬럼을 바꾸는 가장 중요한 지점.
    - FROM public.my_text_table  -> 새 테이블명/스키마로 변경
    - SELECT 컬럼명(code10, title, description, notes, category) -> 새 컬럼명으로 변경
    """
    q = """
    SELECT code10, title, description, notes, category
    FROM public.my_text_table
    WHERE category IS NOT NULL
    """
    return pd.read_sql(q, engine)

def normalize_text(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s

def build_tagged_doc(df: pd.DataFrame) -> pd.Series:
    """
    [STEP-4] 태그 규칙을 바꾸고 싶으면 여기서 변경
    - 예: "[T]" + title + " [D]" + description 처럼 간략화/확장 가능
    - TEXT_COLS 변경 시, 아래 접근도 함께 맞춰 주세요.
    """
    for c in TEXT_COLS:
        if c not in df.columns:
            df[c] = ""
    doc = (
        "[TITLE] " + df["title"].fillna("") +
        " [DESC] " + df["description"].fillna("") +
        " [NOTE] " + df["notes"].fillna("")
    )
    return normalize_text(doc)

def build_tfidf_for_docs(n_docs: int, max_features: int = 200_000) -> TfidfVectorizer:
    """
    [STEP-5] 소량 데이터 안전 설정
      - 문서 수에 따라 min_df/max_df 자동 조정
      - 필요시 ngram_range, min_df/max_df 전략을 도메인에 맞게 튜닝
    """
    if n_docs < 10:
        min_df, max_df = 1, 1.0
    elif n_docs < 50:
        min_df, max_df = 1, 0.99
    else:
        min_df, max_df = 2, 0.95

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True,
    )

def save_classes(classes: List[str]):
    with open(PATHS["classes"], "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

def load_classes() -> List[str]:
    with open(PATHS["classes"], encoding="utf-8") as f:
        return json.load(f)

def compute_class_weights(y: np.ndarray) -> dict:
    cls, cnt = np.unique(y, return_counts=True)
    total = y.shape[0]
    return {int(c): float(total / (len(cls) * n)) for c, n in zip(cls, cnt)}

def parse_code(code10: Optional[str]):
    """
    [STEP-2] 10자리 코드 규칙이 바뀌면 여기 수정
    - 기본: 7자리(main) + 3자리(sub) 숫자
    - 자리수/문자셋 규칙이 달라지면 분기/검증 로직 갱신
    """
    code10 = (code10 or "").strip()
    if len(code10) == 10 and code10.isdigit():
        return code10[:7], code10[7:]
    return None, None

def tier1_from_rules(main7, sub3) -> Optional[str]:
    """
    [STEP-2] 코드 룰 매핑 테이블/컬럼 변경 지점
    - FROM public.code_map  -> 새 테이블명/스키마로 변경
    - 컬럼명(main7, sub3, tier1)도 실제에 맞게 수정
    """
    if not main7 or not sub3:
        return None
    q = sql_text("""
        SELECT tier1
        FROM public.code_map
        WHERE main7 = :m7 AND sub3 = :s3
        LIMIT 1
    """)
    with engine.begin() as conn:
        row = conn.execute(q, {"m7": main7, "s3": sub3}).fetchone()
        return row[0] if row else None


# ========= 1차: XGB(단일 라벨) =========
def train_xgb(
    X_tr_text, y_tr,
    X_va_text: Optional[pd.Series],
    y_va: Optional[np.ndarray],
    class_weights,
    tfidf: TfidfVectorizer
):
    X_tr = tfidf.fit_transform(X_tr_text)

    sw_tr = np.array([class_weights[c] for c in y_tr], dtype=np.float32)

    model = XGBClassifier(
        n_estimators=1200,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="multi:softprob",
        tree_method="hist",
        random_state=42,
    )

    if X_va_text is not None and y_va is not None and len(y_va) > 0:
        X_va = tfidf.transform(X_va_text)
        model.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="mlogloss",
            early_stopping_rounds=50,
            verbose=False
        )
        y_pred = model.predict(X_va)
        print("\n[XGB] Validation Report\n",
              classification_report(y_va, y_pred, digits=4))
    else:
        # 소량 데이터 폴백(검증셋 없이 전체 학습)
        model.fit(X_tr, y_tr, sample_weight=sw_tr, verbose=False)
        print("\n[XGB] Trained without validation set (small data fallback)")

    joblib.dump(tfidf, PATHS["tfidf_xgb"])
    joblib.dump(model, PATHS["xgb"])

def predict_xgb_single(texts: List[str]) -> List[int]:
    if not (os.path.exists(PATHS["tfidf_xgb"]) and os.path.exists(PATHS["xgb"])):
        raise FileNotFoundError("Artifacts not found. Please train first.")
    tfidf = joblib.load(PATHS["tfidf_xgb"])
    model = joblib.load(PATHS["xgb"])
    X = tfidf.transform(texts)
    y = model.predict(X)
    return y.tolist()


# ========= 2차: TF-IDF 코사인 유사도 =========
# [STEP-5] 후보군 유사도 검색용 벡터라이저. 정책을 바꾸려면 여기 튜닝.
_ranker = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.99,
    token_pattern=r"(?u)\b\w+\b",
    sublinear_tf=True
)

def load_tier2_candidates(tier1: str):
    """
    [STEP-3] 2차 후보군 테이블/컬럼 변경 지점
    - FROM public.tier2_candidates -> 새 테이블명/스키마로 변경
    - 컬럼명(tier1, candidate_cd, name, description) 변경 시 SELECT/인덱스 매핑 수정
    """
    q = sql_text("""
        SELECT id, COALESCE(candidate_cd,''), COALESCE(name,''), COALESCE(description,'')
        FROM public.tier2_candidates
        WHERE tier1 = :t1
    """)
    with engine.begin() as conn:
        rows = conn.execute(q, {"t1": tier1}).fetchall()
    ids, texts, payloads = [], [], []
    for r in rows:
        ids.append(r[0])
        texts.append(f"{r[1]} {r[2]} {r[3]}".strip())
        payloads.append({"id": r[0], "candidate_cd": r[1], "name": r[2], "description": r[3]})
    return ids, texts, payloads

def pick_best_by_tfidf(query_text: str, cand_texts: list, cand_payloads: list):
    if not cand_texts:
        return None, None
    X_c = _ranker.fit_transform(cand_texts)
    X_q = _ranker.transform([query_text])
    sims = cosine_similarity(X_q, X_c)[0]
    k = int(sims.argmax())
    return cand_payloads[k], float(sims[k])


# ========= FastAPI =========
class TrainRequest(BaseModel):
    test_size: float = Field(0.2, ge=0.05, le=0.5)
    stratify: bool = True
    drop_rare_labels_min_count: int = Field(1, ge=1)

class PredictItem(BaseModel):
    code10: Optional[str] = None
    title: Optional[str] = ""
    description: Optional[str] = ""
    notes: Optional[str] = ""

class PredictRequest(BaseModel):
    items: List[PredictItem]

class PredictResponseItem(BaseModel):
    tier1: str
    tier2_id: Optional[int] = None
    tier2_similarity: Optional[float] = None
    tier2_candidate_cd: Optional[str] = None
    tier2_name: Optional[str] = None
    tier2_description: Optional[str] = None


app = FastAPI(title="Tier1 Classify + Tier2 TF-IDF Match API")

@app.get("/")
def root():
    return {"message": "OK", "endpoints": ["/train", "/predict"]}

@app.post("/train")
def train(req: TrainRequest):
    with model_lock:
        try:
            df = load_df()
            if df.empty:
                raise HTTPException(400, "my_text_table 에 학습할 데이터가 없습니다.  [STEP-1] 테이블/SQL 확인")

            df["document"] = build_tagged_doc(df)

            # 1) 희귀 라벨 드롭: 최소 2개 이상 유지 (요청값과 무관하게 하한 2)
            min_keep = max(2, req.drop_rare_labels_min_count)
            vc_all = df[LABEL_COL].value_counts()
            keep_labels = vc_all[vc_all >= min_keep].index
            dropped = df[~df[LABEL_COL].isin(keep_labels)].shape[0]
            if dropped > 0:
                print(f"[Info] dropped rare labels (<{min_keep}): {dropped} rows")
            df = df[df[LABEL_COL].isin(keep_labels)].copy()

            if df[LABEL_COL].nunique() < 2:
                raise HTTPException(
                    400,
                    f"라벨 종류가 1개입니다. 각 라벨 최소 2개 이상 확보하세요. 현재 분포: {vc_all.to_dict()}  [STEP-1] 데이터 보강"
                )

            # 2) 라벨 인코딩
            le = LabelEncoder()
            y = le.fit_transform(df[LABEL_COL])
            classes = le.classes_.tolist()

            # 3) 분할 가능 여부 계산(소량 데이터 안전 분기)
            n = len(y)
            k = len(np.unique(y))  # 클래스 수
            safe_for_stratify = (pd.Series(y).value_counts().min() >= 2)

            # test_size를 클래스 수에 맞게 "정수 개수"로 보정
            req_count = int(np.ceil(n * req.test_size))
            min_test = k            # 테스트에 각 클래스가 최소 1개 필요
            max_test = n - k        # 트레인에도 각 클래스가 최소 1개 필요
            can_validate = max_test >= min_test

            if can_validate:
                test_count = max(req_count, min_test)
                test_count = min(test_count, max_test)
                use_stratify = (req.stratify and safe_for_stratify)
                X_tr, X_va, y_tr, y_va = train_test_split(
                    df["document"], y,
                    test_size=test_count, random_state=42,
                    stratify=(y if use_stratify else None)
                )
            else:
                # 검증 불가능(표본이 너무 적음) → 전체로 학습
                X_tr, y_tr = df["document"], y
                X_va, y_va = None, None
                print(f"[Info] validation skipped (n={n}, k={k})")

            # 4) TF-IDF 자동 튜닝 (문서 수 기반)
            tfidf = build_tfidf_for_docs(n_docs=len(X_tr))

            # 5) 클래스 가중치 & 학습
            cw = compute_class_weights(y_tr)
            train_xgb(X_tr, y_tr, X_va, y_va, cw, tfidf)

            # 6) 라벨 클래스 저장
            save_classes(classes)

            return {
                "status": "ok",
                "n_classes": len(classes),
                "class_names": classes,
                "used_validation": bool(y_va is not None and len(y_va) > 0),
                "artifacts": PATHS
            }
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(500, str(e))

@app.post("/predict", response_model=List[PredictResponseItem])
def predict(req: PredictRequest):
    with model_lock:
        try:
            # 아티팩트 존재 검증
            if not (os.path.exists(PATHS["classes"]) and
                    os.path.exists(PATHS["tfidf_xgb"]) and
                    os.path.exists(PATHS["xgb"])):
                raise HTTPException(400, "아직 학습되지 않았습니다. 먼저 /train 실행  [STEP-7]")

            classes = load_classes()
            out: List[PredictResponseItem] = []

            for item in req.items:
                m7, s3 = parse_code(item.code10)  # [STEP-2] 코드 규칙 변동 시 여기 영향
                base_doc = pd.DataFrame([{
                    "title": item.title or "",
                    "description": item.description or "",
                    "notes": item.notes or "",
                }])
                text_doc = build_tagged_doc(base_doc).iloc[0]  # [STEP-4] 태그 규칙 영향
                if m7 and s3:
                    text_doc = f"[CODE7] {m7} [CODE3] {s3} " + text_doc

                # 1차: 룰 → 실패 시 모델
                tier1 = tier1_from_rules(m7, s3)  # [STEP-2] 룰 매핑 테이블명/컬럼 변경 시 영향
                if not tier1:
                    pred_id = predict_xgb_single([text_doc])[0]
                    if pred_id < 0 or pred_id >= len(classes):
                        raise HTTPException(500, f"라벨 인덱스 오류: pred_id={pred_id}, classes_len={len(classes)}")
                    tier1 = classes[pred_id]

                # 2차: 같은 tier1 후보 중 최유사 1건
                ids, texts, payloads = load_tier2_candidates(tier1)  # [STEP-3] 후보 테이블 영향
                if not texts:
                    out.append(PredictResponseItem(tier1=tier1))
                    continue

                best, sim = pick_best_by_tfidf(text_doc, texts, payloads)
                if not best:
                    out.append(PredictResponseItem(tier1=tier1))
                    continue

                out.append(PredictResponseItem(
                    tier1=tier1,
                    tier2_id=best["id"],
                    tier2_similarity=sim,
                    tier2_candidate_cd=best["candidate_cd"],
                    tier2_name=best["name"],
                    tier2_description=best["description"],
                ))

            return out
        except HTTPException:
            raise
        except FileNotFoundError as e:
            raise HTTPException(400, f"아티팩트가 없습니다. 먼저 /train 실행 필요: {e}  [STEP-7]")
        except Exception as e:
            raise HTTPException(500, str(e))
