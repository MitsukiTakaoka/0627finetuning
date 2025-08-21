import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

class DualMaskProcessor:
    def __init__(self, input_dir="masks"):
        """
        白黒マスクと青緑変換の両方を生成するプロセッサ
        
        Args:
            input_dir (str): 入力ディレクトリ（masks）
        """
        self.input_dir = Path(input_dir)
        
        # 出力ディレクトリを設定
        self.bw_mask_dir = Path("bw_masks")          # 白黒マスク用
        self.color_converted_dir = Path("color_converted")  # 青緑変換用
        
        # ディレクトリを作成
        self.bw_mask_dir.mkdir(exist_ok=True)
        self.color_converted_dir.mkdir(exist_ok=True)
        
        print(f"入力ディレクトリ: {self.input_dir}")
        print(f"白黒マスク出力: {self.bw_mask_dir}")
        print(f"青緑変換出力: {self.color_converted_dir}")
    
    def find_numbered_images(self):
        """
        ナンバリングされた画像ファイルを検索
        """
        if not self.input_dir.exists():
            print(f"エラー: 入力ディレクトリ '{self.input_dir}' が存在しません")
            return []
        
        # サポートする画像形式
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
        all_files = []
        
        for ext in extensions:
            files = list(self.input_dir.glob(ext))
            all_files.extend(files)
        
        # 数字で始まるファイルを抽出
        numbered_files = []
        for file in all_files:
            name = file.stem
            try:
                # 数字ファイルを検出（1, 2, 3... または 1.0, 2.0...）
                num = float(name.split('.')[0])
                numbered_files.append((num, file))
            except (ValueError, IndexError):
                continue
        
        # 数値でソート
        numbered_files.sort(key=lambda x: x[0])
        sorted_files = [file for _, file in numbered_files]
        
        print(f"検出された画像: {len(sorted_files)}枚")
        for i, file in enumerate(sorted_files[:10]):
            print(f"  {i+1}. {file.name}")
        if len(sorted_files) > 10:
            print(f"  ... 他{len(sorted_files)-10}枚")
        
        return sorted_files
    
    def detect_lime_green_mask(self, image):
        """
        ライムグリーンの領域を検出してマスクを作成
        """
        # HSV色空間に変換
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # ライムグリーンの検出範囲を定義
        green_ranges = [
            # 範囲1: 基本ライムグリーン
            ([65, 100, 150], [85, 255, 255]),
            # 範囲2: より明るい緑
            ([60, 80, 120], [90, 255, 255]),
            # 範囲3: 黄緑寄り
            ([70, 120, 180], [95, 255, 255]),
            # 範囲4: 広範囲
            ([55, 60, 100], [95, 255, 255])
        ]
        
        # 複数範囲でマスクを作成
        combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        
        for lower, upper in green_ranges:
            lower_np = np.array(lower)
            upper_np = np.array(upper)
            mask = cv2.inRange(hsv, lower_np, upper_np)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # RGB値での補完検出
        b, g, r = cv2.split(image)
        rgb_condition = (
            (g > 200) &  # 緑成分が高い
            (r > 150) &  # 赤成分もある程度（ライムグリーンの特徴）
            (b < 120) &  # 青成分は低め
            (g > r) &    # 緑 > 赤
            (g > b * 1.5)  # 緑 > 青 * 1.5
        )
        rgb_mask = rgb_condition.astype(np.uint8) * 255
        
        # HSVとRGBマスクを結合
        final_mask = cv2.bitwise_or(combined_mask, rgb_mask)
        
        # ノイズ除去処理
        kernel = np.ones((5, 5), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
        
        # メディアンフィルタでスムージング
        final_mask = cv2.medianBlur(final_mask, 5)
        
        return final_mask
    
    def create_bw_mask(self, mask):
        """
        白黒マスクを作成
        マスク領域: 白 (255)
        背景: 黒 (0)
        """
        return mask.copy()
    
    def create_color_converted_image(self, image, mask):
        """
        青緑変換画像を作成
        緑色部分 → 青色
        その他 → 緑色
        """
        # 結果画像を初期化（全体を緑色で塗りつぶし）
        result = np.full_like(image, (0, 128, 0), dtype=np.uint8)  # BGR形式で暗い緑色
        
        # マスク部分（元の緑色領域）を青色に変更
        result[mask > 0] = (255, 0, 0)  # BGR形式で青色
        
        return result
    
    def process_single_image(self, image_path):
        """
        単一画像を処理し、白黒マスクと青緑変換の両方を生成
        """
        try:
            print(f"処理中: {image_path.name}")
            
            # 画像を読み込み
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  エラー: 画像を読み込めませんでした - {image_path}")
                return None
            
            # 画像情報を表示
            height, width = image.shape[:2]
            print(f"  画像サイズ: {width}x{height}")
            
            # ライムグリーン領域を検出
            mask = self.detect_lime_green_mask(image)
            
            # マスク領域の統計
            mask_pixels = np.count_nonzero(mask)
            total_pixels = mask.size
            mask_percentage = (mask_pixels / total_pixels) * 100
            print(f"  検出マスク領域: {mask_percentage:.1f}%")
            
            # 白黒マスクを作成
            bw_mask = self.create_bw_mask(mask)
            
            # 青緑変換画像を作成
            color_converted = self.create_color_converted_image(image, mask)
            
            # 出力ファイルパスを作成（元のファイル名を保持）
            original_name = image_path.name
            bw_output_path = self.bw_mask_dir / original_name
            color_output_path = self.color_converted_dir / original_name
            
            # ファイルを保存
            cv2.imwrite(str(bw_output_path), bw_mask)
            cv2.imwrite(str(color_output_path), color_converted)
            
            print(f"  白黒マスク保存: {bw_output_path}")
            print(f"  青緑変換保存: {color_output_path}")
            
            return {
                'input_path': image_path,
                'bw_mask_path': bw_output_path,
                'color_converted_path': color_output_path,
                'original': image,
                'bw_mask': bw_mask,
                'color_converted': color_converted,
                'mask_percentage': mask_percentage
            }
            
        except Exception as e:
            print(f"  エラー: {e}")
            return None
    
    def process_all_images(self):
        """
        全ての画像を処理
        """
        print("=" * 60)
        print("デュアルマスク処理システム")
        print(f"処理日時: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"実行ユーザー: MitsukiTakaoka")
        print("=" * 60)
        
        # ナンバリングされた画像を検索
        image_files = self.find_numbered_images()
        
        if not image_files:
            print("処理対象の画像が見つかりませんでした。")
            print("masksディレクトリに 1.png, 2.png, 3.png... のような形式のファイルがあることを確認してください。")
            return []
        
        # 全画像を処理
        results = []
        for i, image_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}]", end=" ")
            result = self.process_single_image(image_path)
            if result:
                results.append(result)
        
        print(f"\n" + "=" * 60)
        print(f"処理完了: {len(results)}枚の画像を変換しました")
        print(f"白黒マスク出力: {self.bw_mask_dir}")
        print(f"青緑変換出力: {self.color_converted_dir}")
        print("=" * 60)
        
        return results
    
    def create_processing_summary(self, results):
        """
        処理結果のサマリーを作成
        """
        if not results:
            return
        
        print("\n=== 処理結果サマリー ===")
        
        total_images = len(results)
        total_mask_percentage = sum(r['mask_percentage'] for r in results) / total_images
        
        print(f"処理画像数: {total_images}枚")
        print(f"平均マスク領域: {total_mask_percentage:.1f}%")
        
        # 各フォルダのファイル数を確認
        bw_files = len(list(self.bw_mask_dir.glob("*")))
        color_files = len(list(self.color_converted_dir.glob("*")))
        
        print(f"白黒マスクファイル: {bw_files}枚")
        print(f"青緑変換ファイル: {color_files}枚")
        
        print("\n個別結果:")
        for i, result in enumerate(results, 1):
            print(f"{i:3d}. {result['input_path'].name:15s} - マスク領域: {result['mask_percentage']:5.1f}%")
        
        # サマリーファイルを保存
        summary_path = Path("processing_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("デュアルマスク処理サマリー\n")
            f.write("=" * 40 + "\n")
            f.write(f"処理日時: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC\n")
            f.write(f"実行ユーザー: MitsukiTakaoka\n")
            f.write(f"処理画像数: {total_images}枚\n")
            f.write(f"平均マスク領域: {total_mask_percentage:.1f}%\n")
            f.write(f"白黒マスクファイル: {bw_files}枚\n")
            f.write(f"青緑変換ファイル: {color_files}枚\n\n")
            
            f.write("ファイル別詳細:\n")
            for i, result in enumerate(results, 1):
                f.write(f"{i:3d}. {result['input_path'].name:15s} - マスク領域: {result['mask_percentage']:5.1f}%\n")
        
        print(f"\nサマリーファイル保存: {summary_path}")
    
    def create_sample_comparison(self, results, num_samples=6):
        """
        サンプル比較画像を作成
        """
        if not results:
            return
        
        print("\nサンプル比較画像を作成中...")
        
        # サンプル数を制限
        sample_results = results[:num_samples]
        
        # 各画像の比較を作成
        comparisons = []
        for result in sample_results:
            # 各画像を統一サイズにリサイズ
            original = cv2.resize(result['original'], (200, 150))
            bw_mask = cv2.resize(result['bw_mask'], (200, 150))
            color_converted = cv2.resize(result['color_converted'], (200, 150))
            
            # 白黒マスクをカラー化（表示用）
            bw_mask_colored = cv2.cvtColor(bw_mask, cv2.COLOR_GRAY2BGR)
            
            # 横に3つ並べる（元画像、白黒マスク、青緑変換）
            comparison = np.hstack([original, bw_mask_colored, color_converted])
            comparisons.append(comparison)
        
        # 縦に並べてグリッドを作成
        if comparisons:
            grid = np.vstack(comparisons)
            
            # 比較画像を保存
            comparison_path = Path("sample_comparison.jpg")
            cv2.imwrite(str(comparison_path), grid)
            print(f"サンプル比較画像保存: {comparison_path}")

def main():
    """
    メイン実行関数
    """
    # デュアルマスクプロセッサを初期化
    processor = DualMaskProcessor(input_dir="masks")
    
    # 全画像を処理
    results = processor.process_all_images()
    
    if results:
        # 処理サマリーを作成
        processor.create_processing_summary(results)
        
        # サンプル比較画像を作成
        processor.create_sample_comparison(results)
        
        print(f"\n全ての処理が完了しました！")
        print(f"出力フォルダ:")
        print(f"  - {processor.bw_mask_dir}/ (白黒マスク)")
        print(f"  - {processor.color_converted_dir}/ (青緑変換)")
        print(f"  - processing_summary.txt (処理サマリー)")
        print(f"  - sample_comparison.jpg (サンプル比較)")

if __name__ == "__main__":
    main()
