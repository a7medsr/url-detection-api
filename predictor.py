
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import json
import math
import pickle
import re
import numpy as np
from urllib.parse import urlparse

import tensorflow as tf


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _load(filename):
    return os.path.join(BASE_DIR, 'Models', filename)

with open(_load('model_lgbm_v2.pkl'), 'rb') as f:
    LGBM = pickle.load(f)

CNN = tf.keras.models.load_model(_load('model_cnn.keras'))

with open(_load('model_meta_learner_v2.pkl'), 'rb') as f:
    META = pickle.load(f)

with open(_load('label_encoder_v2.pkl'), 'rb') as f:
    LE = pickle.load(f)

with open(_load('cnn_vocab.json')) as f:
    VOCAB = json.load(f)

with open(_load('cnn_config.json')) as f:
    CFG = json.load(f)

MAX_LEN = CFG['max_len']

FEATURE_COLS = [
    'url_length', 'url_entropy', 'digit_count',
    'digit_ratio', 'letter_ratio', 'is_https',
    'domain_length', 'domain_entropy', 'is_ip_domain',
    'subdomain_count', 'domain_dot_count', 'domain_hyphen_count',
    'tld_length', 'path_length', 'path_depth',
    'path_entropy', 'has_file_ext', 'at_count',
    'hyphen_count', 'underscore_count', 'question_count',
    'equal_count', 'ampersand_count', 'special_char_ratio',
    'has_port', 'query_length', 'param_count',
    'brand_keyword_abuse', 'suspicious_tld_score',
    'scam_keyword_score', 'domain_hyphen_ratio',
]

print("✅ All models loaded successfully")


TRUSTED_DOMAINS_WHITELIST = {
    # Google ecosystem
    'google.com', 'www.google.com', 'mail.google.com',
    'drive.google.com', 'docs.google.com', 'maps.google.com',
    'play.google.com', 'accounts.google.com',
    'youtube.com', 'www.youtube.com', 'googleapis.com',
    'gstatic.com', 'googlevideo.com', 'ytimg.com',
    # Amazon
    'amazon.com', 'www.amazon.com', 'amazonaws.com',
    'amazon.co.uk', 'amazon.de', 'amazon.fr',
    # Microsoft
    'microsoft.com', 'www.microsoft.com', 'office.com',
    'outlook.com', 'live.com', 'azure.com', 'bing.com',
    'login.microsoftonline.com', 'xbox.com', 'skype.com',
    # Apple
    'apple.com', 'www.apple.com', 'icloud.com',
    'itunes.com', 'apps.apple.com',
    # Social media
    'facebook.com', 'www.facebook.com', 'fb.com',
    'messenger.com', 'instagram.com', 'www.instagram.com',
    'twitter.com', 'www.twitter.com', 'x.com',
    'linkedin.com', 'www.linkedin.com',
    'reddit.com', 'www.reddit.com',
    'tiktok.com', 'www.tiktok.com',
    'pinterest.com', 'www.pinterest.com',
    'snapchat.com', 'www.snapchat.com',
    # Streaming
    'netflix.com', 'www.netflix.com',
    'spotify.com', 'www.spotify.com',
    'twitch.tv', 'www.twitch.tv',
    'hulu.com', 'www.hulu.com',
    # Tech & Dev
    'github.com', 'www.github.com', 'gitlab.com',
    'stackoverflow.com', 'stackexchange.com',
    'dropbox.com', 'www.dropbox.com',
    'discord.com', 'www.discord.com',
    'slack.com', 'www.slack.com',
    'zoom.us', 'www.zoom.us',
    'notion.so', 'www.notion.so',
    # Shopping
    'ebay.com', 'www.ebay.com',
    'etsy.com', 'www.etsy.com',
    'walmart.com', 'www.walmart.com',
    'aliexpress.com', 'www.aliexpress.com',
    # Finance
    'paypal.com', 'www.paypal.com',
    'stripe.com', 'www.stripe.com',
    # News
    'bbc.com', 'www.bbc.com', 'bbc.co.uk', 'www.bbc.co.uk',
    'cnn.com', 'www.cnn.com',
    'nytimes.com', 'www.nytimes.com',
    'reuters.com', 'www.reuters.com',
    'theguardian.com', 'www.theguardian.com',
    # Knowledge
    'wikipedia.org', 'en.wikipedia.org',
    'wikimedia.org',
}


def _is_trusted_domain(url: str) -> bool:
    """Check if URL belongs to a known trusted domain"""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().split(':')[0]

        # Exact match
        if domain in TRUSTED_DOMAINS_WHITELIST:
            return True

     
        parts = domain.split('.')
        if len(parts) >= 2:
            base_domain = '.'.join(parts[-2:])
            if base_domain in TRUSTED_DOMAINS_WHITELIST:
                return True

        return False
    except Exception:
        return False



BRAND_KEYWORDS = [
    'paypal', 'ebay', 'amazon', 'apple', 'microsoft',
    'google', 'facebook', 'instagram', 'netflix', 'twitter',
    'bankofamerica', 'wellsfargo', 'chase', 'citibank',
    'dhl', 'fedex', 'ups', 'usps', 'dropbox', 'linkedin',
    'youtube', 'spotify', 'discord', 'twitch', 'tiktok',
]

OFFICIAL_DOMAINS = {
    'paypal':       ['paypal.com', 'paypal.me'],
    'ebay':         ['ebay.com', 'ebay.co.uk', 'ebay.de'],
    'amazon':       ['amazon.com', 'amazon.co.uk', 'amazon.de',
                     'amazon.fr', 'amazon.it', 'amazon.es',
                     'amazonaws.com', 'amazon.com.au'],
    'apple':        ['apple.com', 'icloud.com', 'itunes.com'],
    'microsoft':    ['microsoft.com', 'live.com', 'outlook.com',
                     'office.com', 'microsoftonline.com', 'azure.com',
                     'bing.com', 'xbox.com', 'skype.com'],
    'google':       ['google.com', 'google.co.uk', 'google.de',
                     'gmail.com', 'googleapis.com', 'gstatic.com',
                     'youtube.com', 'googleusercontent.com',
                     'googlevideo.com', 'ytimg.com'],
    'facebook':     ['facebook.com', 'fb.com', 'messenger.com',
                     'fbcdn.net', 'instagram.com'],
    'instagram':    ['instagram.com', 'cdninstagram.com'],
    'netflix':      ['netflix.com', 'nflxvideo.net', 'nflximg.net'],
    'twitter':      ['twitter.com', 'x.com', 't.co', 'twimg.com'],
    'bankofamerica':['bankofamerica.com'],
    'wellsfargo':   ['wellsfargo.com'],
    'chase':        ['chase.com', 'jpmorganchase.com'],
    'citibank':     ['citibank.com', 'citi.com'],
    'dhl':          ['dhl.com', 'dhl.de'],
    'fedex':        ['fedex.com'],
    'ups':          ['ups.com'],
    'usps':         ['usps.com'],
    'dropbox':      ['dropbox.com'],
    'linkedin':     ['linkedin.com'],
    'youtube':      ['youtube.com', 'youtu.be', 'ytimg.com', 'googlevideo.com'],
    'spotify':      ['spotify.com', 'scdn.co'],
    'discord':      ['discord.com', 'discord.gg', 'discordapp.com'],
    'twitch':       ['twitch.tv', 'twitchapps.com'],
    'tiktok':       ['tiktok.com', 'tiktokcdn.com'],
}

SUSPICIOUS_TLDS = {
    'xyz', 'top', 'click', 'live', 'online', 'site',
    'win', 'loan', 'gq', 'ml', 'cf', 'tk', 'pw',
    'buzz', 'icu', 'uno', 'rest', 'space', 'vip',
    'work', 'fun', 'monster', 'beauty', 'hair',
    'cam', 'cfd', 'cyou', 'bar', 'lol', 'sbs',
}

TRUSTED_TLDS = {
    'com', 'org', 'edu', 'gov', 'net', 'mil',
    'uk', 'de', 'fr', 'jp', 'au', 'ca', 'it',
    'nl', 'es', 'br', 'ru', 'cn', 'in', 'mx',
    'se', 'no', 'dk', 'fi', 'be', 'ch', 'at',
    'nz', 'sg', 'hk', 'kr', 'pl', 'pt', 'eg',
    'sa', 'ae', 'za', 'ng', 'ar', 'cl', 'co',
}

SCAM_KEYWORDS = [
    # Prize/reward scams
    'free', 'winner', 'prize', 'gift', 'lucky',
    'reward', 'bonus', 'cashback', 'congratulation',
    'selected', 'won', 'claim', 'voucher', 'coupon',
    # Phishing action words
    'verify', 'secure', 'update', 'confirm', 'validate',
    'authenticate', 'suspend', 'unlock', 'restore',
    'recover', 'unusual', 'alert', 'signin', 'login',
    # Financial urgency
    'billing', 'invoice', 'payment', 'refund', 'expire',
    'overdue', 'limited', 'urgent', 'immediately',
    # Device/tech scams
    'iphone', 'samsung', 'ipad', 'macbook', 'virus',
    'malware', 'infected', 'scan', 'antivirus',
]



def _entropy(text: str) -> float:
    """Shannon entropy — measures randomness of a string"""
    if not text:
        return 0.0
    freq = {}
    for c in text:
        freq[c] = freq.get(c, 0) + 1
    e = 0.0
    for count in freq.values():
        p = count / len(text)
        e -= p * math.log2(p)
    return round(e, 4)


def _is_ip(domain: str) -> int:
    """Check if domain is a raw IP address"""
    return int(bool(re.match(r'^(\d{1,3}\.){3}\d{1,3}$', domain)))


def _brand_keyword_abuse(domain_clean: str) -> int:
    domain_lower = domain_clean.lower()
    for brand in BRAND_KEYWORDS:
        if brand in domain_lower:
            official = OFFICIAL_DOMAINS.get(brand, [brand + '.com'])
            is_official = any(
                domain_lower == od or domain_lower.endswith('.' + od)
                for od in official
            )
            if not is_official:
                return 1
    return 0


def _suspicious_tld_score(domain_clean: str) -> int:
    """
    0 = trusted TLD (.com .org .edu .gov etc)
    1 = neutral TLD
    2 = high-risk TLD (.xyz .top .click .win etc)
    """
    tld = domain_clean.split('.')[-1].lower() if '.' in domain_clean else ''
    if tld in SUSPICIOUS_TLDS:
        return 2
    elif tld in TRUSTED_TLDS:
        return 0
    return 1


def _scam_keyword_score(url: str) -> int:
    """Count scam/phishing keywords in the URL (capped at 5)"""
    url_lower = url.lower()
    count = sum(1 for kw in SCAM_KEYWORDS if kw in url_lower)
    return min(count, 5)


def _domain_hyphen_ratio(domain_clean: str) -> float:
    """Ratio of hyphens in domain — high ratio is suspicious"""
    if len(domain_clean) == 0:
        return 0.0
    return round(domain_clean.count('-') / len(domain_clean), 4)



def extract_features(url: str) -> list:
    """Extract 31 lexical features from a URL string"""
    try:
        parsed       = urlparse(url)
        domain       = parsed.netloc.lower()
        path         = parsed.path
        query        = parsed.query
        domain_clean = domain.split(':')[0]
        domain_parts = domain_clean.split('.')
        subdomain    = '.'.join(domain_parts[:-2]) if len(domain_parts) > 2 else ''

        return [
            len(url),
            _entropy(url),
            sum(c.isdigit() for c in url),
            round(sum(c.isdigit() for c in url) / max(len(url), 1), 4),
            round(sum(c.isalpha() for c in url) / max(len(url), 1), 4),
            int(parsed.scheme == 'https'),

            len(domain_clean),
            _entropy(domain_clean),
            _is_ip(domain_clean),
            len(subdomain.split('.')) if subdomain else 0,
            domain_clean.count('.'),
            domain_clean.count('-'),
            len(domain_parts[-1]) if domain_parts else 0,

            len(path),
            path.count('/'),
            _entropy(path),
            int(bool(re.search(
                r'\.(exe|php|js|html|htm|asp|zip|rar|pdf|dll|bat|sh|py)$',
                path.lower()
            ))),

            url.count('@'),
            url.count('-'),
            url.count('_'),
            url.count('?'),
            url.count('='),
            url.count('&'),
            round(
                sum(not c.isalnum() and c not in ['/', '.', ':']
                    for c in url) / max(len(url), 1), 4
            ),

            len(query),
            query.count('&') + 1 if query else 0,

            int(bool(parsed.port)),

            _brand_keyword_abuse(domain_clean),
            _suspicious_tld_score(domain_clean),
            _scam_keyword_score(url),
            _domain_hyphen_ratio(domain_clean),
        ]

    except Exception:
        return [0] * 31


def tokenize_url(url: str) -> list:
    """Convert URL string to padded integer sequence for CNN"""
    tokens = [VOCAB.get(c, VOCAB['<UNK>']) for c in str(url)[:MAX_LEN]]
    tokens += [0] * (MAX_LEN - len(tokens))
    return tokens



def predict(url: str) -> dict:
    url = url.strip()
    if not url:
        return {'error': 'Empty URL provided'}

    if not url.startswith('http://') and not url.startswith('https://'):
        url = 'http://' + url

    if _is_trusted_domain(url):
        return {
            'url':          url,
            'label':        'benign',
            'confidence':   1.0,
            'probabilities': {
                'benign': 1.0, 'defacement': 0.0,
                'malware': 0.0, 'phishing': 0.0
            },
            'is_malicious': False,
            'source':       'whitelist'
        }

    try:
        features   = extract_features(url)
        lgbm_probs = LGBM.predict_proba([features])[0]

        tokens     = tokenize_url(url)
        cnn_input  = np.array([tokens])
        cnn_probs  = CNN.predict(cnn_input, verbose=0)[0]

        meta_input  = np.hstack([lgbm_probs, cnn_probs]).reshape(1, -1)
        final_probs = META.predict_proba(meta_input)[0]
        final_label = LE.inverse_transform([np.argmax(final_probs)])[0]
        confidence  = float(np.max(final_probs))

        return {
            'url':          url,
            'label':        final_label,
            'confidence':   round(confidence, 4),
            'probabilities': {
                cls: round(float(prob), 4)
                for cls, prob in zip(LE.classes_, final_probs)
            },
            'is_malicious': final_label != 'benign',
            'source':       'model'
        }

    except Exception as e:
        return {'error': str(e), 'url': url}


def predict_batch(urls: list) -> list:
    """Predict threat class for a list of URLs"""
    return [predict(url) for url in urls]


if __name__ == '__main__':
    test_urls = [
        # Should be BENIGN
        ('https://www.google.com',                                          'benign'),
        ('https://www.amazon.com/dp/B08N5WRWNW',                           'benign'),
        ('https://www.youtube.com/watch?v=b333X5FlHW4&list=RDaV2uaQSB6',  'benign'),
        ('https://www.amazon.com',                                          'benign'),
        ('https://github.com/user/repo',                                    'benign'),
        ('https://www.youtube.com/watch',                                   'benign'),
        # Should be PHISHING
        ('http://paypa1-secure-login.verify-account.com/signin',            'phishing'),
        ('http://free-iphone-winner.xyz/claim?user=victim&token=abc123',    'phishing'),
        ('http://amazon-secure-login.xyz/account/verify',                   'phishing'),
        # Should be MALWARE
        ('http://192.168.1.1/malware/payload.exe',                          'malware'),
        ('http://badsite.top/download/ransomware.zip',                      'malware'),
    ]

    print("\n=== PREDICTION TEST ===\n")
    correct = 0
    total   = len(test_urls)

    for url, expected in test_urls:
        result = predict(url)
        label  = result.get('label', 'ERROR')
        conf   = result.get('confidence', 0) * 100
        src    = result.get('source', 'model')
        ok     = '✅' if label == expected else '❌'
        if label == expected:
            correct += 1

        print(f"{ok} [{expected:<11}→{label:<11}] {conf:5.1f}% [{src}]")
        print(f"   {url[:70]}")
        print()

    print(f"Score: {correct}/{total} correct")