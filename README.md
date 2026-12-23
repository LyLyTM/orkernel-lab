# orkernel-lab — OPTIMAL cho mô hình sai: chẩn đoán đa diện tăng dần, exact trên mô hình nhỏ

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Shi–Bo–Zhan, *Is Optimal Status Enough? Incremental Polyhedral Diagnostics for
Optimization Modeling with LLMs* (arXiv:2612.36606, nộp 22/12/2026). **Chỉ abstract
được đọc**: mô hình dưới đây là tái dựng tường minh của lab, không phải hệ thống
OR-Kernel của tác giả; các số 71,4% thất bại zero-shot trả nghiệm tối ưu hữu hạn
nhưng sai, 82,1% Macro Pass@1, cổng cảnh báo bỏ qua 83,9% terminal audit **không**
được tái lập ở đây. Mọi con số trong README đều do benchmark của repo này tính ra.

## Mô hình lab

- Mô hình tối ưu nhỏ (2–4 biến, `x ≥ 0`): hàm mục tiêu tuyến tính, ràng buộc chia
  thành **khối** có thứ tự push (resource/demand/bounds, capacity, linking…),
  khai báo nguyên theo biến. Bốn họ: production 2 sản phẩm (nguyên), knapsack
  nhị phân, diet 3 biến liên tục, facility với liên kết Big-M `x ≤ M·y`.
- Solver exact tự cài: LP bằng liệt kê đỉnh (khử Gauss `Fraction`), không bị chặn
  bằng liệt kê tia cực biên của nón suy thoái (recession cone), ILP bằng liệt kê
  hộp nguyên (oracle độc lập), IIS bằng liệt kê tập con tối thiểu vô nghiệm.
- **Mutant lỗi mô hình có kiểm soát** trên mô hình đúng đã biết: đảo dấu bất đẳng
  thức, bỏ ràng buộc, RHS ×1/2, RHS ×2, đảo dấu hệ số, thêm ràng buộc siết thừa,
  bỏ tính nguyên, hoán đổi hệ số mục tiêu, Big-M quá nhỏ/quá lớn, bỏ cả khối.
- Phân loại kết quả so với mô hình đúng: `correct` / **`silent_wrong`** (solver
  trả OPTIMAL nhưng điểm tối ưu bị mô hình đúng bác bỏ hoặc giá trị thật dưới
  optimum — điểm mutant được chấm theo hàm mục tiêu *thật*) / `infeasible` /
  `unbounded` (hai loại sau là lỗi "ồn", tự lộ).
- Chẩn đoán không biết mô hình đúng: push/pop từng khối (khối đầu tiên làm vô
  nghiệm + pop-and-skip), IIS của LP, **margin** (slack từng ràng buộc tại tối ưu
  LP của mutant), **cảnh báo hình thức** kiểu bài báo (thiếu nguyên: tối ưu LP
  phân số trên biến khai báo nguyên; Big-M bleed: ràng buộc Big-M binding kèm
  biến nguyên phân số; tia không bị chặn) và cổng chỉ audit khi có cảnh báo,
  sửa cục bộ bằng cách bỏ một khối rồi giải lại.

## Phát hiện chính (số exact từ `benchmarks/bench.py`, 8 bảng, ~23 giây)

1. **Lỗi im lặng áp đảo lỗi ồn.** Census production 600 mutant: 145 đúng,
   **440 silent_wrong, chỉ 15 infeasible, 0 unbounded** — 96,7% thất bại là
   OPTIMAL-nhưng-sai. Theo loại: đảo dấu bất đẳng thức im lặng **90/90**,
   đảo dấu hệ số 80/90, bỏ ràng buộc/RHS×1/2/RHS×2/siết thừa đều 60/90,
   bỏ nguyên và hoán đổi mục tiêu 15/30. Knapsack: cả 7 loại mutant đều
   im lặng 3/3. Diet liên tục: đảo dấu 3/3 im lặng. Chỉ bỏ đồng thời khối
   bounds + resource ở mô hình liên tục mới lộ UNBOUNDED; bỏ riêng từng khối
   vẫn OPTIMAL (đúng hoặc im lặng).
2. **Push/pop định vị đúng khối lỗi — nhưng chỉ nhờ thứ tự push.** Trên 15
   mutant infeasible, khối đầu tiên làm vô nghiệm trùng khối bị mutate
   **15/15** với thứ tự resource→demand→bounds; đảo ngược thứ tự push thì
   sai **15/15** (khối được ghi tội là khối *cuối cùng hoàn thiện* IIS theo
   thứ tự push, không phải khối chứa lỗi). IIS thì không phụ thuộc thứ tự:
   duy nhất, cỡ 3, và chứa ràng buộc bị mutate trong **15/15** trường hợp —
   nhưng IIS chỉ tồn tại khi lỗi đã ồn; 440 lỗi im lặng không có IIS nào.
3. **Margin là tín hiệu thật nhưng một chiều.** Tại tối ưu LP của 350 mutant
   im lặng (không tính bỏ ràng buộc), ràng buộc bị mutate binding **228/350
   (65,1%)** so với 409/1460 (28,0%) ở ràng buộc thường. Phân theo hướng lỗi:
   mutant *siết* mô hình binding tuyệt đối (RHS×1/2: 60/60, siết thừa: 60/60)
   vì optimum bị ép vào chính ràng buộc sai; mutant *nới/đảo* thường slack
   (đảo dấu: 30/90, RHS×2: 30/60, đảo dấu hệ số: 48/80) — margin mù đúng với
   nửa số hướng lỗi, và slack trung bình của ràng buộc lỗi (5,69) còn lớn hơn
   ràng buộc thường (5,33) do các ca đảo dấu slack rất lớn.
4. **Big-M: sai cả hai phía, cảnh báo bắt ngược phía.** Facility đúng M=10
   (optimum 7). M=6, 8 (quá nhỏ): OPTIMAL im lặng sai (3, 5), LP gap = 0,
   **không cảnh báo nào**. M≥12 (quá lớn): ILP vẫn đúng 7 nhưng LP gap lớn dần
   1/2 → 3/2 → 27/10 → 297/100, tiến về đúng chi phí cố định 3 khi M→∞
   (y\* = 10/M), và cảnh báo missing-integrality + Big-M bleed bắn mọi lần.
   Cổng cảnh báo vì vậy audit các mô hình *đúng nhưng nới lỏng yếu* và bỏ qua
   các mô hình *sai nhưng chặt*.
5. **Cổng cảnh báo hình thức, ở dạng ngây thơ, chống tương quan với lỗi.**
   Trên 607 mô hình (census + facility): cảnh báo bắn ở **42,3% mô hình đúng**
   (63/149) nhưng chỉ **21,5% mô hình im lặng sai** (95/442) và 0/16 infeasible.
   Audit-chỉ-khi-cảnh-báo bỏ qua 74,0% số lần audit nhưng chỉ bắt 95/442 lỗi
   im lặng — vì cảnh báo thiếu-nguyên bắn mỗi khi tối ưu LP phân số (thường
   gặp ở mô hình nguyên đúng), trong khi mutant siết mô hình thường làm tối ưu
   LP *nguyên* và tắt cảnh báo. (Đây là cổng lab tự định nghĩa từ abstract,
   không phải cổng của tác giả.)
6. **Sửa cục bộ bằng bỏ khối: chữa lỗi ồn, phá lỗi im lặng.** Bỏ khối chứa lỗi
   (oracle block) trên mutant infeasible khôi phục đúng optimum **15/15**
   (kể cả khi khối bỏ theo first_bad của push/pop). Trên mutant im lặng, bỏ
   khối lỗi chỉ khôi phục đúng 52/410, còn **358/410 overshoot** — giá trị vượt
   optimum thật vì khối bị bỏ chứa cả ràng buộc đúng. Không có guard so với
   mô hình đúng thì "sửa" một lỗi im lặng thành một lỗi im lặng khác, lớn hơn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test, ~0,2 giây
python3 -m benchmarks.bench             # 8 bảng exact, ~23 giây
```

## Giới hạn

Chỉ abstract được đọc; định nghĩa khối/cảnh báo/guard của OR-Kernel thật, cách
LLM sinh mô hình và mọi benchmark của tác giả không được tái lập. Census là
mutant một-lỗi trên họ mô hình nhỏ tự dựng (tối đa 4 biến, toàn nguyên hoặc
toàn liên tục — chưa có mô hình hỗn hợp nguyên thật), nên tỉ lệ im lặng là tính
chất của census này, không phải ước lượng cho mô hình LLM sinh ra. IIS là IIS
của LP relaxation; vô nghiệm chỉ-do-nguyên chưa được census riêng. Hướng mở:
đọc toàn văn đối chiếu định nghĩa cảnh báo/guard thật, mutant hai lỗi tương
tác, mô hình hỗn hợp nguyên với branch-and-bound exact, margin chuẩn hoá theo
norm hệ số, cổng cảnh báo học ngưỡng từ census thay vì quy tắc cố định, sửa
cục bộ có guard (chỉ chấp nhận sửa khi điểm sửa khả thi với mọi khối còn lại
và giá trị không vượt cận trên LP của mô hình gốc).

## English summary

Exact small-model lab (stdlib Python, `Fraction` arithmetic) inspired by the
abstract of Shi–Bo–Zhan, *Is Optimal Status Enough?* (arXiv:2612.36606); only
the abstract was read and no author system or numbers are reproduced. Small
LP/ILP models in ordered constraint blocks are mutated with controlled
modeling errors (flipped senses, dropped constraints, scaled RHS, sign flips,
spurious tightening, dropped integrality, swapped objective, wrong Big-M),
solved exactly (vertex enumeration, recession-cone rays, integer-box oracle,
subset IIS), and diagnosed blind via push/pop block traces, IIS, LP cut
margins, and formal alerts (missing integrality, Big-M bleed, unbounded ray)
with an audit-on-alert gate. Findings: 440/455 failures are silent
OPTIMAL-but-wrong (sense flips 90/90); push/pop first-bad-block localization
is 15/15 in push order and 0/15 reversed, while the unique size-3 IIS always
contains the mutated constraint but exists only for loud failures; mutated
constraints bind at the mutant LP optimum 65.1% vs 28.0% for others, always
for tightening mutations (120/120) and rarely for loosening ones; too-small
Big-M is silent with zero LP gap and no alert, too-large Big-M is correct yet
alerts with gap → fixed cost; the naive alert gate fires on 42.3% of correct
models but only 21.5% of silent ones, catching 95/442 silent errors while
skipping 74.0% of audits; dropping the faulty block repairs infeasible
mutants 15/15 but overshoots the true optimum in 358/410 silent ones.
