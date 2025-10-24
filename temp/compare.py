import pandas as pd
import sys

def compare_csv(file1, file2):
    # CSV 읽기
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    # 필수 열 확인
    required_cols = {"filename", "predicted_label"}
    if not required_cols.issubset(df1.columns) or not required_cols.issubset(df2.columns):
        print("❌ 두 파일 모두 'filename'과 'predicted_label' 열을 포함해야 합니다.")
        return

    # 비교 대상 열만 선택
    df1 = df1[["filename", "predicted_label"]].drop_duplicates().sort_values(by=["filename", "predicted_label"]).reset_index(drop=True)
    df2 = df2[["filename", "predicted_label"]].drop_duplicates().sort_values(by=["filename", "predicted_label"]).reset_index(drop=True)

    # 비교
    if df1.equals(df2):
        print("✅ 두 CSV 파일의 내용이 완전히 동일합니다.")
    else:
        print("❌ 두 CSV 파일의 내용이 다릅니다.\n")
        # 차이점 출력
        diff1 = df1.merge(df2, how="outer", indicator=True).query('_merge == "left_only"')
        diff2 = df1.merge(df2, how="outer", indicator=True).query('_merge == "right_only"')

        if not diff1.empty:
            print("➡ 첫 번째 파일에만 존재하는 행:")
            print(diff1[["filename", "predicted_label"]])

        if not diff2.empty:
            print("\n➡ 두 번째 파일에만 존재하는 행:")
            print(diff2[["filename", "predicted_label"]])

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("사용법: python compare_csv.py <file1.csv> <file2.csv>")
        sys.exit(1)

    compare_csv(sys.argv[1], sys.argv[2])
