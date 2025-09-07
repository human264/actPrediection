-- ===== 기본 문서 테이블 (학습용) =====
DROP TABLE IF EXISTS public.my_text_table;
CREATE TABLE public.my_text_table (
  id          BIGSERIAL PRIMARY KEY,
  code10      VARCHAR(10),               -- 7자리 + 3자리 숫자 코드(옵션)
  title       TEXT,
  description TEXT,
  notes       TEXT,
  category    TEXT NOT NULL,            -- 1차 라벨(정답)
  created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_my_text_table_category ON public.my_text_table(category);

-- ===== 1차 라벨 룰 매핑(코드 → tier1) =====
DROP TABLE IF EXISTS public.code_map;
CREATE TABLE public.code_map (
  main7  VARCHAR(7) NOT NULL,
  sub3   VARCHAR(3) NOT NULL,
  tier1  TEXT NOT NULL,
  PRIMARY KEY (main7, sub3)
);

-- ===== 2차 후보군 (대분류별 세부 후보) =====
DROP TABLE IF EXISTS public.tier2_candidates;
CREATE TABLE public.tier2_candidates (
  id           BIGSERIAL PRIMARY KEY,
  tier1        TEXT NOT NULL,          -- 1차 라벨(대분류)
  candidate_cd TEXT,
  name         TEXT,
  description  TEXT
);
CREATE INDEX IF NOT EXISTS idx_tier2_tier1 ON public.tier2_candidates(tier1);
