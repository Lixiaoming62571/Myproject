import argparse
import base64
import requests
import os
import json
import ipdb

parser = argparse.ArgumentParser(prog='taichu for test datasets', description='Use Chatgpt4 for identification of hidden dangers')
parser.add_argument('--output_dir', type = str, default='./taichu_output')
parser.add_argument('--image_dir', type = str, default='./image')
parser.add_argument('--prompt_type', type = str, default='type_4', choices=['type_1', 'type_2', 'type_3', 'type_4'])
args = parser.parse_args()

api_key = "b2ko4mmp2e8m88obro5f0quc"

# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

# Function to get prompt
def get_prompt(prompt_type):
    if prompt_type == 'type_1':
        prompt = "作为一个工地隐患检查人员，你的任务是根据施工工地图片，识别出一条最明显的隐患点，然后写出对应的隐患描述和整改意见。"
    elif prompt_type == 'type_2':
        prompt = "隐患点的共11类包括：['高处作业未正确使用安全带', '基坑支护措施不到位', '灭火器未按规定要求放置', '配电箱未及时锁闭', '起重吊装设备钢丝绳磨损、断丝严重，搭接长度不足', " \
                 "'汽车吊、随车吊、泵车支腿未全部伸出、未垫枕木进行作业', '设备安全防护设施、装置缺失或失效', '未按规定穿戴反光安全服', '未按规定配置灭火器、消防设施等', '未按规定设置接地线或接地不良'," \
                 "'现场防护栏等安全防护设施缺失、破损或设置不规范']\n\n" \
                 "作为一个工地隐患检查人员，你的任务是根据施工工地图片，识别出一条最明显的隐患点，然后写出对应的隐患描述和整改意见。"
    elif prompt_type == 'type_3':
        prompt = "作为一个工地隐患检查人员，你的任务是根据施工工地图片，识别出一条最明显的隐患点，然后写出对应的隐患描述和整改意见。具体格式如下：\n" \
                 "***隐患点***：\n" \
                 "***隐患描述***：\n" \
                 "***整改意见***：\n"
    else:
        prompt = "隐患点的共11类包括：['高处作业未正确使用安全带', '基坑支护措施不到位', '灭火器未按规定要求放置', '配电箱未及时锁闭', '起重吊装设备钢丝绳磨损、断丝严重，搭接长度不足', " \
                 "'汽车吊、随车吊、泵车支腿未全部伸出、未垫枕木进行作业', '设备安全防护设施、装置缺失或失效', '未按规定穿戴反光安全服', '未按规定配置灭火器、消防设施等', '未按规定设置接地线或接地不良'," \
                 "'现场防护栏等安全防护设施缺失、破损或设置不规范']\n\n" \
                 "作为一个工地隐患检查人员，你的任务是根据施工工地图片，识别出一条最明显的隐患点，然后写出对应的隐患描述和整改意见。具体格式如下：\n" \
                 "***隐患点***：\n" \
                 "***隐患描述***：\n" \
                 "***整改意见***：\n"
    return prompt

if __name__ == '__main__':
    image_list = os.listdir(args.image_dir)
    output_dir = os.path.join(args.output_dir, args.prompt_type)
    os.makedirs(output_dir, exist_ok=True)

    for image in image_list:
        image_dir = os.path.join(args.image_dir, image)
        image_name = os.listdir(image_dir)[0]
        image_path = os.path.join(args.image_dir, image, image_name)
        # Getting the base64 string
        base64_image = encode_image(image_path)

        # Getting the prompt
        prompt = get_prompt(args.prompt_type)

        headers = {'Authorization': f'Bearer {api_key}'}

        params = {
            "picture": f"{base64_image}",
            "question": f"{prompt}",
            "model_code": "taichu_vqa",
            "api_key": f"{api_key}",
            "context": "",
            "temperature": 0.8,
            "top_p": 0.9,
            "repetition penalty":1.5
        }

        response = requests.post('https://ai-maas.wair.ac.cn/maas/v1/model_api/invoke', json=params, headers=headers)
        if response.status_code == 200:
            print(response.json())
        else:
            body = response.content.decode('utf-8')
            print(f'request failed,status_code:{response.status_code},body:{body}')

        result = response.json()['data']['content']
        result_name = image.split('.')[0]
        output_filename = os.path.join(output_dir, f'{result_name}.txt')
        with open(output_filename, 'w', encoding='utf-8') as file:
            file.write(result)