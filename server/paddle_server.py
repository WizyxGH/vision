import logging
import os
import sys
from pathlib import Path
from flask import Flask, request, jsonify

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['FLAGS_enable_pir_api'] = '0'

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from pipeline.ocr.engine import get_ocr_engine, run_ocr_on_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('PaddleServer')

app = Flask(__name__)


@app.route('/ocr', methods=['POST'])
def perform_ocr():
    data = request.json
    if not data or 'image_path' not in data:
        return jsonify({'error': 'Missing image_path'}), 400

    image_path = data['image_path']
    lang = data.get('lang', 'en')

    if not os.path.exists(image_path):
        return jsonify({'error': 'Image file not found'}), 400

    try:
        ocr = get_ocr_engine(lang, use_textline_orientation=True)
        lines = run_ocr_on_image(ocr, image_path)
        words = [
            {
                'text': item['text'],
                'confidence': item['confidence'],
                'box': item['poly'],
            }
            for item in lines
        ]
        full_text = [item['text'] for item in lines]
        overall_conf = (sum(item['confidence'] for item in lines) / len(lines)) if lines else 0.0

        return jsonify({
            'text': '\n'.join(full_text),
            'confidence': overall_conf,
            'words': words,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = 3002
    logger.info(f"Starting PaddleOCR server on port {port}")
    app.run(host='127.0.0.1', port=port, debug=False)
