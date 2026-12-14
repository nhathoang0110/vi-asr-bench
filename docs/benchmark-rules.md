# Luật benchmark ASR tiếng Việt (suite `vi-asr`, luật phiên bản 1.2)

Tài liệu này là một phần của bộ luật đã ghim: mã băm của nó nằm trong `suites/FROZEN.sha256`. Mọi thay đổi về sau phải ra phiên bản suite mới kèm nhật ký, không sửa tại chỗ.

## 1. Bộ test và cách tính trung bình

Suite test nằm ở `suites/vi-asr.yaml`. Mỗi tập được ghim theo repo, revision và split; script `scripts/download_test_sets.py` tải đúng revision đó và báo lỗi khi số câu lệch con số đã ghim.

| Nhóm | Đơn vị tính trung bình | Ghi chú |
|------|------------------------|---------|
| A | bud500, cv17, fleurs, gigaspeech2, lsvsc, phoaudiobook, vimd, vivos | 8 đơn vị, mỗi đơn vị một tập |
| B | vietmed; domain-block; speech-massive | 3 đơn vị |

- WER của một tập là tổng số lỗi chia tổng số âm tiết tham chiếu của tập đó.
- Đơn vị `domain-block` gộp bốn tập chuyên ngành (công nghệ, tài chính, giáo dục, hành chính) theo tổng lỗi trên tổng âm tiết. Bốn tập này rất nhỏ và do cùng một nhóm phát hành, nên chúng chỉ có một phiếu trong trung bình nhóm B.
- Trung bình nhóm là trung bình cộng WER của các đơn vị trong nhóm.
- Split của LSVSC là split của bản sao trên Hugging Face; chưa đối chiếu được với split của bài báo gốc.

Suite dev (`suites/vi-asr-dev.yaml`) có cùng cách tính và dùng cho mọi quyết định trong lúc phát triển model. Split dev của VietMed và Speech-MASSIVE nằm trong suite dev, dù phần test của hai bộ này thuộc nhóm B. Vì vậy nhóm B là "ngoài dữ liệu train", không phải "chưa từng được nhìn thấy khi chọn model".

## 2. Audio đầu vào

Mọi model nhận cùng một audio: script tải giải mã file gốc, trộn về mono, đổi về 16 kHz bằng `soxr` chất lượng HQ, ghi FLAC 16 bit. Adapter không được đọc file gốc.

## 3. Chuẩn hóa văn bản

Tham chiếu và bản chép lời đi qua cùng một hàm `vi_asr_bench.text_normalize.normalize`, theo thứ tự:

1. Đưa về NFC và chữ thường.
2. Đổi chữ số thành chữ theo luật cố định (mục 4).
3. Mọi ký tự không phải chữ cái thành khoảng trắng.
4. Đưa vị trí dấu thanh của vần `oa`, `oe`, `uy` về một kiểu (`hoà` thành `hòa`, `thuỷ` thành `thủy`); âm tiết bắt đầu bằng `qu` giữ dấu trên nguyên âm sau `u` (`quý`).
5. Gộp các cách đọc số tương đương (mục 4).

Đơn vị đếm lỗi là âm tiết: một dãy chữ cái giữa hai khoảng trắng. Lỗi gồm thay, xóa và chèn.

## 4. Chữ số

Phần lớn tham chiếu viết số bằng chữ, còn nhiều model viết số bằng chữ số. Bộ chuẩn hóa đổi chữ số thành chữ cho cả hai phía:

- Số nguyên đọc theo cách chuẩn (`1005` là "một nghìn không trăm linh năm"). Số có số 0 đứng đầu và dãy dài hơn 15 chữ số đọc từng chữ số.
- `1.500` và `1,500` là một nghìn năm trăm: nhóm ba chữ số sau dấu chấm hoặc dấu phẩy được hiểu là hàng nghìn, trừ khi số bắt đầu bằng 0 (`0,500` là số thập phân). Số có đúng một dấu mà không thuộc trường hợp trên là số thập phân, đọc "phẩy". Dãy có nhiều dấu không theo quy luật hàng nghìn (`1.2.3`, `1,23,456`) được đọc thành từng số riêng. Giới hạn 15 chữ số áp cho cả số có dấu phân cách.
- `%` đọc "phần trăm". Một số đơn vị viết liền sau số được đọc thành chữ: km, kg, cm, mm, ml, ha, m, m2, m3, km2, km/h, °C, h.
- `8h30` và `8:30` đọc "tám giờ ba mươi". `20/11` đọc "hai mươi tháng mười một"; `20/11/2024` và `11/2024` thêm "năm".
- Chữ và số dính nhau được tách ra (`U23` thành "u hai mươi ba").

Sau đó các cách đọc tương đương được đưa về một dạng: `ngàn` và `nghìn`; `tỉ` và `tỷ`; `bẩy` và `bảy`; `lăm`, `nhăm` và `năm` sau hàng chục; `mốt` và `một` sau `mươi`; `tư` và `bốn` sau `mươi`, sau `thứ` và sau `tháng` ("thứ tư" và "thứ 4", "tháng tư" và "tháng 4"); `nhất` và `một` sau `thứ` ("thứ nhất" và "thứ 1"); `linh` và `lẻ`; `chấm` và `phẩy` giữa hai chữ số; "không trăm" sau `nghìn`, `triệu`, `tỷ` được bỏ ("hai nghìn không trăm linh năm" và "hai nghìn lẻ năm" là một); cách nói tắt "hai mốt", "ba lăm" được hiểu là "hai mươi mốt", "ba mươi lăm".

Hạn chế đã biết. Việc gộp cách đọc cũng gộp luôn vài cặp từ khác nghĩa: "mười lăm" và "mười năm" thành một, nên lỗi lẫn `l` với `n` của model ở đúng vị trí này không bị tính. Luật đổi số không biết người nói đã đọc con số thế nào. Một model viết `2024` được chấm theo cách đọc chuẩn, nên bị tính lỗi nếu người nói đọc "hai không hai bốn". Khoảng số (`10-15`), phân số, số La Mã, tiền tệ viết tắt và các cách nói tắt khác ("hai tư", "trăm rưỡi") không được xử lý. Vì vậy mỗi kết quả luôn được báo theo hai cách:

- `full`: mọi câu của tập.
- `digit_free`: chỉ những câu mà tham chiếu gốc không chứa chữ số.

Cách `digit_free` chỉ bỏ câu theo tham chiếu. Câu có tham chiếu viết số bằng chữ vẫn được tính, và ở đó model viết chữ số vẫn chịu hạn chế nêu trên.

Số chính dùng để xếp hạng và xét luật thắng (`primary_metric`) là một trong hai cách trên. Nó được chọn một lần, sau khi đã có bảng điểm của các model đối chứng theo cả hai cách và trước khi Eliana-ASR có bất kỳ kết quả train nào. Lựa chọn và ngày chọn được ghi vào `suites/vi-asr.yaml`.

## 5. Câu bị bỏ và kết quả thiếu

- Câu có tham chiếu rỗng sau chuẩn hóa không được tính.
- Mỗi câu của tập phải có một bản chép lời. Thiếu câu nào thì tập đó chưa được chấm; harness không tự coi câu thiếu là câu rỗng. Với tập chỉ công bố số lỗi, file số lỗi phải có đủ số câu của tập. Model còn tập chưa được chấm thì chưa có trung bình nhóm, và luật thắng trả về "chưa kết luận được" chứ không phải "không đạt".
- Model trả về chuỗi rỗng, kể cả khi API từ chối hoặc lỗi sau số lần thử lại cho phép, thì mọi âm tiết tham chiếu của câu đó là lỗi xóa.

## 6. Chế độ chấm

- Chế độ chính là `offline`: model nhận cả câu, dùng cách giải mã mặc định của tác giả, không dùng mô hình ngôn ngữ ngoài. Audio dài hơn giới hạn của model được xử lý theo cách tác giả hướng dẫn. Cách giải mã của từng model nằm trong adapter của nó. Với Eliana-ASR, cách giải mã mặc định là CTC greedy.
- Kết quả có mô hình ngôn ngữ ngoài, nếu có, được báo ở cột riêng và không tham gia xếp hạng hay luật thắng.
- Chế độ `streaming-<c>`: model chép lời theo chunk dài `c` giây và chỉ được nhìn trước tối đa một chunk. Mỗi cỡ chunk có đúng một tên, viết gọn: `streaming-0.48`, `streaming-1`.
- Ở chế độ streaming, sau khi hết audio harness chỉ đưa thêm lặng vừa đủ để model giải mã hết phần audio có lời: với model cần ngữ cảnh phải cho mỗi chunk, là tới hết chunk chứa khung cuối của câu cộng ngữ cảnh phải đó. Harness không đưa thêm chunk toàn lặng nào sau đó, vì lặng số tuyệt đối không có trong audio thật và có thể làm model phát ra chữ không có trong câu. Cách kết câu của từng model nằm trong adapter của nó.

## 7. Hạng nhanh/streaming

Một model thuộc hạng khi thỏa cả hai điều kiện:

1. Không quá 400 triệu tham số.
2. Qua phép kiểm streaming của harness (`vi_asr_bench/probe_streaming.py`) với cỡ chunk không quá 1 giây.

Phép kiểm dùng 20 câu cố định của tập dev FLEURS (các câu dài từ 8 giây, lấy theo thứ tự chuỗi của id). Với mỗi câu, harness chọn thời điểm T gần giữa câu, rồi so bản chép lời streaming của câu gốc với bản chép lời của hai câu chỉ khác ở phần sau T (phần đuôi bị đảo ngược theo thời gian, và phần đuôi bị thay bằng nhiễu trắng). Mọi âm tiết model phát ra cho audio trước T trừ một chunk phải giống hệt nhau. Số âm tiết đó được ước lượng bằng bản chép lời của riêng phần đầu câu, trừ hai âm tiết cho từ nằm vắt qua ranh giới và độ trễ phát của bộ giải mã. Model phải đạt trên cả 20 câu, và trung bình mỗi câu phải có ít nhất ba âm tiết bị ràng buộc; ít hơn thì phép kiểm bị coi là không đạt vì không đủ căn cứ.

Phép kiểm là điều kiện cần, và dung sai của nó tính bằng âm tiết chứ không bằng giây. Hai âm tiết là khoảng nửa giây lời nói, nên phép kiểm chắc chắn bắt được model chuẩn hóa theo cả câu và model nhìn trước xa hơn chừng một chunk cộng nửa giây; model nhìn trước ít hơn mức đó có thể lọt. Nó cũng không đo chi phí tính toán của mỗi chunk. Adapter chỉ được khai `supports_streaming` khi dùng chế độ streaming chính thức của tác giả.

Bảng thành viên hạng (`suites/class-membership.yaml`) do phép kiểm sinh ra, trước lượt chấm đầy đủ của từng model. Bảng không nằm trong danh sách ghim vì mỗi model mới thêm một dòng; tiêu chí ở mục này thì đã ghim. Khi xét luật thắng, mỗi dòng "qua phép kiểm" của bảng được đối chiếu với file kết quả của phép kiểm trong `results/streaming-probe/`; lệch nhau thì chưa kết luận được.

## 8. Cờ "có train cùng miền"

Một model được gắn cờ ở một đơn vị khi dữ liệu train của nó, theo công bố của chính tác giả, có cùng nguồn với tập test của đơn vị đó. Ví dụ đã biết: gipformer được gắn cờ ở `domain-block`, vì bốn tập chuyên ngành do chính nhóm làm model này phát hành. Cờ được in trong bảng và không đổi điểm số hay thứ hạng. Danh sách cờ nằm ở `suites/train-overlap.yaml`.

## 9. Khoảng tin cậy

Hai model được so bằng bootstrap cặp đôi trên hiệu trung bình nhóm: 10.000 lượt, seed 20261123, lấy mẫu lại có hoàn lại trong từng tập. Khi manifest có mã người nói, mã bản ghi hoặc mã câu thì lấy mẫu theo cụm đó; khi không có thì lấy mẫu theo câu (bud500, lsvsc và bốn tập chuyên ngành). Khoảng tin cậy 95% là hai phân vị 2,5% và 97,5%.

Hai hạn chế. Khi một tập có ít cụm (VIVOS có 19 người đọc, VietMed 27 người nói, GigaSpeech2 và Speech-MASSIVE 30 cụm), bootstrap theo cụm cho khoảng hẹp hơn mức danh nghĩa; kết quả so sánh in kèm số cụm của tập ít cụm nhất. Dãy số ngẫu nhiên phụ thuộc phiên bản numpy, nên khoảng tin cậy chỉ tái lập đúng từng chữ số với phiên bản numpy ghi kèm bảng kết quả.

## 10. Luật thắng

Nguyên văn luật đã chốt cho Eliana-ASR:

> Trong hạng (từ 400M tham số trở xuống, qua phép kiểm streaming của harness), WER trung bình thấp nhất trên cả nhóm A lẫn nhóm B, offline, greedy, không LM; khoảng tin cậy bootstrap 95% so với model đứng nhì không chứa 0; streaming 0,48 giây không kém model stream được tốt nhất còn lại trong hạng.

`check_win_rule.py` kiểm năm điều kiện, đều theo số chính:

1. Model thuộc hạng (mục 7).
2. Trung bình nhóm A ở chế độ `offline` thấp hơn mọi model khác trong hạng.
3. Trung bình nhóm B ở chế độ `offline` thấp hơn mọi model khác trong hạng.
4. Ở mỗi nhóm, khoảng tin cậy 95% của hiệu so với model đứng nhì trong hạng nằm hoàn toàn dưới 0.
5. Model đã qua phép kiểm streaming ở chunk không quá 0,48 giây, và trung bình nhóm A của nó ở chế độ `streaming-0.48` không cao hơn trung bình nhóm A ở chế độ streaming của model stream được tốt nhất trong số các model khác của hạng, mỗi model ở cỡ chunk mà nó đã qua phép kiểm.

"Greedy, không LM" trong câu luật nói về Eliana-ASR; các model đối chứng dùng cách giải mã mặc định của tác giả (mục 6). "Không kém" ở điều kiện 5 là so hai số trung bình, không dùng khoảng tin cậy.

Model đối chứng của điều kiện 5 không được chỉ định trước: đó là model khác trong hạng có trung bình nhóm A ở chế độ streaming thấp nhất. Mọi model trong hạng phải có đủ kết quả streaming ở cỡ chunk mà nó đã qua phép kiểm, nếu không thì chưa kết luận được.

Luật thắng chỉ so trong hạng. Model ngoài hạng vẫn có mặt trong bảng.

## 11. Dùng tập test

- Các model đối chứng được chấm trên tập test ngay khi adapter của chúng chạy được.
- Eliana-ASR chỉ được chấm trên tập test một lần, sau khi cấu hình và checkpoint đã được chọn bằng suite dev. Mỗi lần chấm test của Eliana-ASR được ghi vào nhật ký (ngày, checkpoint, lý do) và nhật ký được công bố cùng kết quả.
- Không dùng kết quả trên tập test để chọn cấu hình, checkpoint, hay ngưỡng nào của Eliana-ASR.

## 12. Công bố kết quả

- Harness không phân phối lại audio và văn bản tham chiếu của bất kỳ tập nào.
- Bản chép lời từng câu của mỗi model được công bố ở `results/hyps/`, để người khác chấm lại mà không cần chạy model.
- PhoAudiobook cấm phân phối lại, và bản chép lời của model mạnh gần như trùng tham chiếu. Với tập này (`publish_hyps: false`), harness chỉ công bố số lỗi từng câu ở `results/errors/`: mã câu, số âm tiết tham chiếu, số lỗi thay, xóa, chèn, cờ `digit_free`, và mã băm của cụm người nói.

## 13. Lịch sử phiên bản luật

- **1.0** (tag `suite-v1`, ghim trước khi có kết quả train đầu tiên): điều kiện 5 so với một model đối chứng chỉ định trước, chạy lại ở `streaming-0.48`.
- **1.1** (tag `suite-v1.1`, 2026-12-02): điều kiện 5 so với model stream được tốt nhất còn lại trong hạng thay cho model chỉ định trước; model đó bị bỏ khỏi suite và bảng kết quả theo quyết định của chủ dự án, không vì điểm số. Bộ test, chuẩn hóa, cách tính điểm, tiêu chí hạng và các điều kiện 1–4 giữ nguyên. Thay đổi được làm sau khi model ứng viên đã chấm test; model ứng viên vượt model bị bỏ ở mọi điều kiện, và điều kiện 5 mới không dễ hơn điều kiện cũ vì nó so với model tốt nhất còn lại thay vì một model cố định.
- **1.2** (tag `suite-v1.2`, 2026-12-06): quy định cách kết câu ở chế độ streaming (mục 6). Trước đó, adapter của các model Zipformer chạy bằng sherpa-onnx đưa thêm một chunk cộng 0,3 giây lặng sau câu; chunk lặng thừa đó làm model chèn chữ ở cuối câu và làm điểm streaming của chúng kém đi (đo trên dev nhóm A: 0,15–0,42 điểm tùy model và cỡ chunk). Các hàng chạy qua đường streaming của những model này trên test được chấm lại theo luật mới; mọi model khác, kể cả model ứng viên đã chấm test, không đổi vì cách kết câu của chúng không đổi. Bộ test, chuẩn hóa, cách tính điểm, tiêu chí hạng và các điều kiện thắng giữ nguyên. Thay đổi chỉ có thể làm đối thủ tốt lên, nên không làm luật thắng dễ hơn cho model ứng viên.
