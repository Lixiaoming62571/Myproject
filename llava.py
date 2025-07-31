import os

import ipdb

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from llava.eval.run_llava import eval_model
import argparse
import random
import os.path as op

parser = argparse.ArgumentParser(prog='Chatgpt4 for test datasets',
                                 description='Use LLaVA for identification of hidden dangers')
parser.add_argument('--output_dir', type=str, default='./llava_output')
parser.add_argument('--image_dir', type=str, default='./gaosu_images')
parser.add_argument('--prompt_type', type=str, default='type_4', choices=['type_1', 'type_2', 'type_3', 'type_4'])
parser.add_argument('--result_num', type=str, default='1', choices=['1,3,5'])
parser.add_argument('--shuffle', type=bool, default=False)
parser_args = parser.parse_args()


def get_prompt(prompt_type, result_num):
        prompt = f"作为一个工地隐患检查人员，你的任务是根据施工工地图片，写出{result_num}条最明显的隐患类别，然后写出对应的隐患描述和整改意见。"
    elif prompt_type == 'type_2':
        prompt = "隐患类别的共15类包括:['未按规定穿戴反光安全服', '高处作业未正确使用安全带', '配电箱未及时锁闭', '未按规定配置灭火器、消防设施等', " \
                 "'现场防护栏等安全防护设施缺失、破损或设置不规范', '设备安全防护设施、装置缺失或失效', '起重吊装设备钢丝绳磨损、断丝严重，搭接长度不足', " \
                 "'汽车吊、随车吊、泵车支腿未全部伸出、未垫枕木进行作业', '基坑支护措施不到位', '灭火器未按规定要求放置', '未按规定设置接地线或接地不良', " \
                 "'安全警示标志标识缺失或设置不规范', '灭火器压力不足，灭火器、消防设施等未按规定进行检查、维护'," \
                 "'不符合“三级配电两级漏电保护、一机一闸一漏一箱”要求', '电缆外皮破损或敷设不规范']\n\n" \
                 f"作为一个工地隐患检查人员，你的任务是根据施工工地图片，写出{result_num}条最明显的隐患类别，然后写出对应的隐患描述和整改意见。"
    elif prompt_type == 'type_3':
        prompt = f"作为一个工地隐患检查人员，你的任务是根据施工工地图片，写出{result_num}条最明显的隐患类别，然后写出对应的隐患描述和整改意见。具体格式如下：\n" \
                 "隐患类别:<隐患类别>\n" \
                 "隐患描述:<隐患描述>\n" \
                 "整改意见:<整改意见>\n"
    else:
        prompt = "隐患类别的共15类包括:['未按规定穿戴反光安全服', '高处作业未正确使用安全带', '配电箱未及时锁闭', '未按规定配置灭火器、消防设施等', " \
                 "'现场防护栏等安全防护设施缺失、破损或设置不规范', '设备安全防护设施、装置缺失或失效', '起重吊装设备钢丝绳磨损、断丝严重，搭接长度不足', " \
                 "'汽车吊、随车吊、泵车支腿未全部伸出、未垫枕木进行作业', '基坑支护措施不到位', '灭火器未按规定要求放置', '未按规定设置接地线或接地不良', " \
                 "'安全警示标志标识缺失或设置不规范', '灭火器压力不足，灭火器、消防设施等未按规定进行检查、维护'," \
                 "'不符合“三级配电两级漏电保护、一机一闸一漏一箱”要求', '电缆外皮破损或敷设不规范']\n\n" \
                 f"作为一名工地隐患检查员，你需要对施工现场的图片进行检查，找出其中最明显的{result_num}条隐患，并从上述15种隐患类别中确定所属隐患类别。随后，请撰写该隐患对应的隐患描述和整改意见。具体格式如下:\n" \
                 "隐患类别:<隐患类别>\n" \
                 "隐患描述:<隐患描述>\n" \
                 "整改意见:<整改意见>\n"
        # prompt = "The categories of hazards include a total of 15 types: \n" \
        #          "1. Failure to wear reflective safety clothing as required\n" \
        #          "2. Incorrect use of safety belts during high-altitude work\n" \
        #          "3. Distribution box not locked in a timely manner\n" \
        #          "4. Fire extinguishers and fire-fighting facilities not configured as required\n" \
        #          "5. Missing, damaged, or improperly set safety barriers\n" \
        #          "6. Missing or ineffective safety protective devices and installations\n" \
        #          "7. Severe wear or broken wires in the hoisting equipment's steel ropes, insufficient overlap length\n" \
        #          "8. Truck cranes, mounted cranes, and pump truck legs not fully extended or not using wooden blocks for operation\n" \
        #          "9. Insufficient foundation pit support measures\n" \
        #          "10. Fire extinguishers not placed according to regulations\n" \
        #          "11. Ground wires not set as required or poorly grounded\n" \
        #          "12. Missing or improperly set safety warning signs\n" \
        #          "13. Insufficient pressure in fire extinguishers, and failure to check and maintain fire extinguishers and facilities as required\n" \
        #          "14. Non-compliance with the requirements for 'three-level distribution and two-level leakage protection, one machine, one switch, one leakage, one box''\n" \
        #          "15. Damaged cable insulation or improper installation\n\n" \
        #          f"As a construction site hazard inspector, you need to review images of the construction site, identify the most obvious hazard, and determine its category from the above 15 types. " \
        #          f"Then, please write the corresponding hazard description and corrective action suggestions. The specific format is as follows:\n" \
        #          f"Hazard Category: <Hazard Category>\n" \
        #          f"Hazard Description: <Hazard Description>\n" \
        #          f"Corrective Action Suggestions: <Corrective Action Suggestions>\n"
    return prompt
# load pretrained model
# model_path = "liuhaotian/llava-v1.5-7b"
# model_path = "liuhaotian/llava-v1.6-mistral-7b"
model_path = "liuhaotian/llava-v1.6-vicuna-7b"
tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=get_model_name_from_path(model_path)
)

image_list = os.listdir(parser_args.image_dir)
if parser_args.shuffle:
    random.shuffle(image_list)
    output_dir = os.path.join(parser_args.output_dir, parser_args.prompt_type, parser_args.result_num + '_' + 'shuffle')
else:
    output_dir = os.path.join(parser_args.output_dir, parser_args.prompt_type, parser_args.result_num)
os.makedirs(output_dir, exist_ok=True)

i = 1
for image in image_list:
    image_path = os.path.join(parser_args.image_dir, image)
    result_name = image.split('.')[0]
    output_filename = os.path.join(output_dir, f'{result_name}.txt')

    if op.exists(output_filename):
        continue

    # Getting the image
    image_file = image_path
    print(image_file)

    # Getting the prompt
    prompt = get_prompt(parser_args.prompt_type, parser_args.result_num)

    args = type('Args', (), {
        "model_path": model_path,
        "model_base": None,
        "model_name": get_model_name_from_path(model_path),
        "query": prompt,
        "conv_mode": None,
        "image_file": image_file,
        "sep": ",",
        "temperature": 0,
        "top_p": None,
        "num_beams": 1,
        "max_new_tokens": 512
    })()

    output = eval_model(args)

    with open(output_filename, 'w', encoding='utf-8') as file:
        file.write(output)

    i += 1

    if i == 10:
        ipdb.set_trace()