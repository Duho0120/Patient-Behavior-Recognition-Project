# Skeleton-Based Fall Detection Portfolio Structure

## Portfolio Storyline

Skeleton 기반 낙상 감지 모델을 구축한 뒤, baseline 실험에서 발견한 class imbalance와 ROI 경계 혼동 문제를 LDAM-DRW와 ROI 기반 공간 해석으로 해결해 Bed Exit 중심 성능을 개선했다.

이 포트폴리오는 단순히 모델 성능을 나열하는 것이 아니라, **문제 정의 -> 실험 설계 -> baseline 분석 -> 문제 발견 -> 개선 -> 최종 결과**의 흐름으로 구성한다.

## Slide Writing Principle

맥킨지식 슬라이드 구성 원칙을 적용한다.

- **Action title**: 각 슬라이드 제목은 주제가 아니라 결론 문장으로 작성한다.
- **One slide, one message**: 한 장에는 하나의 핵심 주장만 담는다.
- **Pyramid principle**: 결론을 먼저 제시하고, 아래에서 근거와 시각화로 뒷받침한다.
- **SCQA flow**: 상황, 문제, 질문, 답변의 흐름으로 전체 스토리를 구성한다.
- **MECE**: 문제를 class imbalance, ROI 경계 혼동, 최종 분석으로 분리해 겹치지 않게 설명한다.

## 8-Slide Portfolio Structure

### 1. Skeleton 기반 접근은 개인정보 부담을 줄이면서 낙상/이탈 행동을 분류하기에 적합하다

**Purpose**

문제 배경과 접근 방식을 한 장에서 설명한다.

**Key points**

- 병원/요양 환경에서 낙상과 침대 이탈은 빠른 감지가 필요한 위험 행동이다.
- RGB 이미지 기반 모델은 개인정보와 배경 의존성 문제가 있다.
- Skeleton 기반 접근은 자세와 움직임 중심으로 행동을 해석할 수 있다.
- 목표는 `Normal`, `Bed Exit`, `Wandering`, `Fall` 4-class 행동 분류이다.

**Recommended visuals**

- RGB frame -> pose skeleton -> action classifier pipeline
- 이미지 기반 모델 vs skeleton 기반 모델 비교 다이어그램
- 위험 행동 감지 서비스 흐름도

---

### 2. 본 문제는 30-frame skeleton window를 입력으로 하는 4-class 시계열 분류 문제로 정의했다

**Purpose**

input/output과 데이터 구성을 명확히 정의한다.

**Key points**

- Input: skeleton keypoints, confidence, ROI 좌표, frame window sequence
- Output: 4-class action label
- 일정 길이의 frame window를 입력으로 받아 행동을 예측한다.
- class distribution을 통해 데이터 불균형 가능성을 미리 보여준다.

**Recommended visuals**

- 30-frame sliding window 구성 그림
- skeleton keypoint 예시
- ROI polygon 예시
- class distribution bar chart

---

### 3. Raw skeleton baseline에서는 Transformer가 가장 안정적이었지만 Bed Exit 탐지 성능은 여전히 부족했다

**Purpose**

모델 후보를 비교하고 baseline 문제를 제시한다.

**Key points**

- raw 51개 skeleton feature만 사용해 baseline을 구성한다.
- LSTM, ST-GCN, Transformer를 같은 조건에서 비교한다.
- LSTM은 temporal baseline, ST-GCN은 skeleton graph baseline, Transformer는 attention 기반 sequence baseline으로 둔다.
- Transformer가 가장 안정적이었지만 Bed Exit F1은 여전히 개선 여지가 있다.

**Recommended visuals**

- 모델별 클래스별 F1-score grouped/subplot bar chart
- Accuracy / Macro F1 overall performance bar chart
- baseline confusion matrix

**Notebook**

- `V00_baseline_model_comparison.ipynb`

---

### 4. 초기 성능 저하는 다수 클래스 중심 학습으로 인해 Bed Exit decision boundary가 불리해진 것이 원인이었다

**Purpose**

첫 번째 문제를 class imbalance로 정의한다.

**Key points**

- 전체 accuracy만 보면 성능이 좋아 보일 수 있다.
- 그러나 안전상 중요한 `Bed Exit` 클래스의 F1-score가 낮다.
- class imbalance로 인해 다수 클래스 중심의 decision boundary가 형성될 수 있다.
- 따라서 전체 accuracy보다 Macro F1과 Bed Exit F1을 중요 지표로 본다.

**Recommended visuals**

- train/validation class distribution
- baseline class-wise F1 chart
- Bed Exit F1 강조 callout
- confusion matrix에서 Bed Exit 관련 오류 강조

---

### 5. LDAM-DRW 적용 후 Bed Exit와 같은 중요 클래스의 분류 성능이 개선되어 class imbalance 문제를 완화했다

**Purpose**

첫 번째 해결책과 결과를 설명한다.

**Key points**

- LDAM은 클래스별 샘플 수에 따라 margin을 다르게 부여한다.
- 소수 클래스 또는 경계에서 불리한 클래스에 더 큰 margin을 적용한다.
- DRW는 학습 후반부에 class weight를 적용해 학습 안정성과 imbalance 보정을 함께 고려한다.
- 여러 angle/view 구성과 LDAM-DRW를 통해 Bed Exit 중심 성능을 개선한다.

**Recommended visuals**

- LDAM margin 개념도 또는 수식
- LDAM-DRW 적용 전/후 class-wise F1 chart
- Bed Exit F1, Macro F1 improvement chart
- training curve

**Message to emphasize**

단순 class weight가 아니라, class imbalance 상황에서 decision boundary 자체를 보정하는 loss function을 적용했다.

---

### 6. Skeleton 좌표만으로는 ROI 근처의 앉은 자세와 실제 Bed Exit를 안정적으로 구분하기 어려웠다

**Purpose**

두 번째 문제를 ROI 경계 혼동으로 정의한다.

**Key points**

- 환자가 침대/의자 ROI 안 또는 근처에 앉아 있는 경우 `Normal`과 `Bed Exit`이 헷갈린다.
- skeleton 좌표만으로는 "침대 근처에 있음"과 "침대 밖으로 나가는 중"을 구분하기 어렵다.
- Bed Exit는 단순 위치가 아니라 ROI 기준 무게중심 이동으로 해석해야 한다.

**Recommended visuals**

- Normal sitting vs Bed Exit example
- ROI 없는 skeleton-only 사례
- ROI box overlay
- confusion matrix에서 Normal/Bed Exit 또는 Bed Exit/Wandering 혼동 강조

---

### 7. ROI를 기준 좌표계로 활용하자 무게중심 이동 기반의 Bed Exit 판단이 가능해졌다

**Purpose**

두 번째 해결책과 결과를 설명한다.

**Key points**

- ROI를 단순 box가 아니라 공간 해석 기준으로 사용한다.
- 환자가 ROI 근처에 있는지가 아니라, 무게중심이 ROI 밖으로 이동하는지를 모델에 반영한다.
- COM, torso lean, ROI 방향성, 발 지지점 관계를 활용한다.
- feature 추가 자체를 강조하지 말고, ROI 기반 공간 해석 방식으로 설명한다.

**Recommended visuals**

- Left: ROI 적용 전 실패 사례
- Right: ROI/COM/Lean 적용 후 개선 사례
- skeleton + ROI polygon + COM point + lean vector overlay
- ROI EdgeCase vs COM Lean final performance comparison

**Message to emphasize**

ROI를 "위치 정보"가 아니라, 무게중심 이동과 침대 이탈 방향을 판단하는 기준 좌표계로 재정의했다.

---

### 8. 최종 모델은 위험 행동 중심 지표를 개선했으며, 남은 오류는 전이 구간과 view 차이에서 주로 발생했다

**Purpose**

최종 성능과 한계, 향후 개선 방향을 정리한다.

**Key points**

- 최종 모델은 Transformer 기반 sequence classifier에 LDAM-DRW와 ROI 기반 공간 해석을 결합했다.
- 전체 accuracy뿐 아니라 Bed Exit F1, Macro F1을 함께 개선했다.
- view/scenario별 error analysis로 모델의 취약 지점을 확인했다.
- t-SNE와 window label diagnostics는 한계 분석 및 향후 개선 방향으로 짧게 언급한다.

**Recommended visuals**

- final performance summary table
- version-wise performance chart
- final confusion matrix
- view별 error rate
- scenario별 error count
- t-SNE 또는 window label policy diagnostic은 appendix 또는 한계 분석용

---

## Performance Table Draft

| Version | Main Change | Accuracy | Macro F1 | Bed Exit F1 |
|---|---:|---:|---:|---:|
| V00 Transformer | Raw skeleton baseline | 0.846 | 0.708 | 0.517 |
| V01 Dynamic Feature | Dynamic feature baseline | 0.841 | 0.717 | 0.597 |
| V07 ROI EdgeCase | Many ROI-related signals | 0.877 | 0.800 | 0.722 |
| V07 COM Lean Final | LDAM-DRW + ROI/COM/Lean | 0.890 | 0.823 | 0.760 |

> Note: If validation splits/support differ across versions, present this as an ablation trend rather than a perfectly controlled absolute comparison.

## Visual Asset Checklist

- [ ] RGB -> skeleton -> classifier pipeline
- [ ] 30-frame window diagram
- [ ] class distribution bar chart
- [ ] model-wise class F1 baseline chart
- [ ] baseline overall performance chart
- [ ] baseline confusion matrix
- [ ] LDAM-DRW concept diagram or formula
- [ ] pre/post LDAM class-wise F1 chart
- [ ] ROI + skeleton overlay
- [ ] COM point and lean vector overlay
- [ ] ROI before/after example
- [ ] final version-wise performance chart
- [ ] final confusion matrix
- [ ] view-level error rate chart
- [ ] scenario-level error analysis chart

## What To Emphasize

- AI/ML Engineer 역량은 모델 하나를 학습하는 것이 아니라, 문제와 데이터 특성을 보고 실험 후보를 설계하는 데서 드러난다.
- LSTM, ST-GCN, Transformer는 각각 temporal, graph, attention baseline으로 설명한다.
- 최신/SOTA 모델은 실험 후보 조사표로 언급하되, 발표 본문에서는 직접 실험한 baseline과 개선 과정을 중심으로 설명한다.
- 전체 accuracy보다 Bed Exit F1, Macro F1, class-wise F1을 강조한다.
- feature 추가를 강조하지 말고, 문제 원인에 맞는 공간 해석 기준을 설계했다고 설명한다.

## What To Avoid

- "feature를 많이 추가했다"는 식의 설명
- aux head를 핵심 개선으로 강조하는 설명
- augmentation을 강점처럼 과도하게 강조하는 설명
- accuracy 하나만으로 성능을 설명하는 방식
- 최신 모델 이름만 나열하고 문제와 연결하지 않는 방식

