"""Bộ chấm bài dùng chung cho mọi chặng. Bạn không cần sửa file này."""


def chay(bai_list, ns, ten_chang):
    print(f"=== {ten_chang} ===")
    dat = 0
    for ten, test in bai_list:
        try:
            test(ns)
            print(f"✅ {ten}")
            dat += 1
        except NotImplementedError:
            print(f"⏳ {ten}: chưa làm")
        except AssertionError as e:
            print(f"❌ {ten}: {e}")
        except Exception as e:  # lỗi trong code của bạn
            print(f"💥 {ten}: lỗi khi chạy: {type(e).__name__}: {e}")
    print(f"--- Đạt {dat}/{len(bai_list)} bài ---")
    if dat == len(bai_list):
        print("🎉 Xong chặng này! Sang chặng tiếp theo nhé.")
    return dat
