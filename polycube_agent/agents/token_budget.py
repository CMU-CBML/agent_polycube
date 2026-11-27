"""Input estimates with explicit model-specific image accounting; no network or model calls."""
import base64
import binascii
import io
import json
import math

from PIL import Image


def validate_image_policy(policy):
    """Two kinds: 'qwen_vl' (the Qwen-VL patch grid, exact for the configs shipped here) and 'pixels', a plain
    estimate for other models: ceil(width * height / pixels_per_token) + per_image, taken from the provider's
    documentation of how it counts image tokens.  None reserves a fixed `image_token_reserve` per image."""
    if policy is None:
        return
    if isinstance(policy, dict) and policy.get('kind') == 'pixels':
        if type(policy.get('pixels_per_token')) is not int or policy['pixels_per_token'] <= 0:
            raise ValueError('image token policy pixels needs a positive integer pixels_per_token')
        if type(policy.get('per_image', 0)) is not int or policy.get('per_image', 0) < 0:
            raise ValueError('image token policy pixels needs a non-negative integer per_image')
        return
    if not isinstance(policy, dict) or policy.get('kind') != 'qwen_vl':
        raise ValueError('unknown image token policy')
    for key in ('patch_size', 'merge_size', 'min_pixels', 'max_pixels'):
        if type(policy.get(key)) is not int or policy[key] <= 0:
            raise ValueError(f'image token policy needs a positive integer {key}')
    if policy['min_pixels'] > policy['max_pixels']:
        raise ValueError('image token min_pixels exceeds max_pixels')


def qwen_image_tokens(width, height, policy):
    """Still-image grid after HF Qwen smart_resize, then spatial merging.

    Matches the Hugging Face Qwen-VL image processor of the Qwen3.8 models the shipped configs use.
    Keep parameters explicit: other Qwen versions/processor overrides may use different values.
    Returns visual tokens only; image delimiters are added by the caller.
    """
    if min(width, height) <= 0 or max(width, height) / min(width, height) > 200:
        raise ValueError('unsupported image dimensions/aspect ratio')
    factor = policy['patch_size'] * policy['merge_size']
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > policy['max_pixels']:
        beta = math.sqrt(height * width / policy['max_pixels'])
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < policy['min_pixels']:
        beta = math.sqrt(policy['min_pixels'] / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return (h // factor) * (w // factor)


def image_reserve(item, fallback, policy):
    if policy is None:
        return fallback, {'method': 'fixed_fallback', 'reason': 'no model-specific policy', 'tokens': fallback}
    try:
        url = item['image_url']['url']
        if not url.startswith('data:image/') or ';base64,' not in url:
            raise ValueError('only embedded images can be counted without fetching')
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(data)) as img:
            if getattr(img, 'n_frames', 1) != 1:
                raise ValueError('only still images are supported')
            width, height = img.size
        if policy.get('kind') == 'pixels':
            tokens = math.ceil(width * height / policy['pixels_per_token']) + policy.get('per_image', 0)
            return tokens, {'method': 'pixels', 'width': width, 'height': height, 'tokens': tokens}
        visual = qwen_image_tokens(width, height, policy)
        return visual + 2, {'method': 'qwen_vl_grid', 'width': width, 'height': height,
                            'visual_tokens': visual, 'tokens': visual + 2}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, binascii.Error,
            Image.DecompressionBombError) as exc:
        return fallback, {'method': 'fixed_fallback', 'reason': str(exc), 'tokens': fallback}


def input_reserve(value, image_tokens: int, image_policy=None, details=None) -> int:
    """UTF-8 bytes for text/structure; grid-derived counts for supported embedded images.
    Text remains a conservative estimate, not exact chat-template tokenization.
    """
    images = []

    def scrub(item):
        if isinstance(item, dict):
            if item.get('type') == 'image_url':
                _, info = image_reserve(item, image_tokens, image_policy)
                images.append(info)
                return {'type': 'image_url'}
            return {k: scrub(v) for k, v in item.items()}
        if isinstance(item, list):
            return [scrub(v) for v in item]
        return item

    text = json.dumps(scrub(value), ensure_ascii=False, separators=(',', ':'))
    text_bytes = len(text.encode('utf-8'))
    total_images = sum(row['tokens'] for row in images)
    if details is not None:
        details.update(text_bytes=text_bytes, image_tokens=total_images, images=images)
    return text_bytes + total_images
