# import requests
# import json

# url = "https://ssmt.iiit.ac.in/onemt"

# headers = {
#     'Content-Type': 'application/json',
#     'Accept': 'application/json'
# }

# def call_mt(text, source_language='eng', target_language='hin'):
#     data = {'text': text, 'source_language':source_language, 'target_language':target_language, 'mode': 'versionvMD'}
#     r = requests.post(url, headers=headers, json=data)
#     output = json.loads(r.text)['data']
#     return output


# print(call_mt("this is testing",'eng','hin'))



text = "\u0921\u0947\u0935\u093f\u0921 \u091c\u0947. \u092e\u0948\u0925\u094d\u092f\u0942\u091c \u0926\u094d\u0935\u093e\u0930\u093e \u0932\u093f\u0916\u0947 \u0917\u090f \u0938\u092d\u0940 \u0917\u0940\u0924 \u0938\u093f\u0935\u093e\u092f \u091c\u0939\u093e\u0901 \u0909\u0932\u094d\u0932\u0947\u0916 \u0915\u093f\u092f\u093e \u0917\u092f\u093e \u0939\u094b\u0964"
decoded = text.encode("utf-8").decode("unicode_escape")
print(decoded)
print(text)
# डेविड जे. मैथ्यूज द्वारा लिखे गए सभी गीत सिवाय जहाँ उल्लेख किया गया हो।


# डेविड जे. मै यूज द्वारा लिखे गए सभी गीत सिवाय ज ाँ उ लेख किया गया हो।
डेविड जे. मै यूज द्वारा लिखे गए सभी गीत सिवाय ज ाँ उ लेख किया गया हो।