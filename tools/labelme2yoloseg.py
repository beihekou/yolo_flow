import os
import json
import argparse
import random
import shutil
import yaml

#author：xja@njit
#email：xjacqj@163.com


labels = {
    "belt":0
    #"concrete_pour_truck":1,
    #"excavator":2
}

def  parse_args():
    parser = argparse.ArgumentParser(description="labelme(json) to yolo-segment(txt)")
    parser.add_argument("--image_dir", required=True, type=str, help="directory keeped images(jpg,png,etc)")
    parser.add_argument("--json_dir", required=True, type=str, help='directory keeped jsons')
    #{save_dir}/train/images
    #{save_dir}/train/labels
    #{save_dir}/val/images
    #{save_dir}/val/labels
    parser.add_argument("--save_dir", required=True, type=str, default=".", help="directory will keep dataset")
    parser.add_argument("--train_ratio", type=float, default="0.9", help="split ratio for train/val datasets, eg:0.9 indicates 90 for train and 10 for val")
    args = parser.parse_args()
    if args.image_dir =='' or args.json_dir =='' or args.save_dir=='':
        parser.print_help()
        return '', '', '', 0.9

    else:
        return args.image_dir, args.json_dir, args.save_dir, args.train_ratio



def get_image_json_pairs(image_path, json_path):
    try:
        image_json_pairs = []
        image_files = []
        image_files_with_path = []
        for root, dirs, files in os.walk(image_path):
            for one_file in files:
                path = os.path.join(root, os.path.basename(one_file))
                if path.endswith('.jpg'): #后缀是jpg
                    image_files.append(os.path.basename(one_file))
                    image_files_with_path.append(path)
        json_files = []
        json_files_with_path = []
        for root, dirs, files in os.walk(json_path):
            for one_file in files:
                path = os.path.join(root, os.path.basename(one_file))
                if path.endswith('.json'): 
                    json_files.append(os.path.basename(one_file))
                    json_files_with_path.append(path)
        for i in range(len(image_files)):
            for j in range(len(json_files)):
                if image_files[i].split('.')[0] == json_files[j].split('.')[0]:
                    image_json_pairs.append([image_files[i], image_files_with_path[i], json_files_with_path[j]])
                    break
        return image_json_pairs
    except BaseException as e:
        print(e)
        return []
    
def get_obj_num(image_json_pairs, labels):
    classes = labels.keys()
    for image_json_pair in image_json_pairs:
        json_file = image_json_pair[2]
        try :
            with open(json_file, 'r') as f:
                json_data = json.load(f)
                json_obj_num = {}
                for cls in classes:
                    json_obj_num[cls] = 0
                for obj in json_data['shapes']:
                    cls = obj['label']
                    if cls not in classes :
                        continue
                    json_obj_num[cls] = json_obj_num[cls] + 1
                image_json_pair.append(json_obj_num)
        except BaseException as e:
            print(e)
    return image_json_pairs


def split_train_files(image_json_pairs, labels, ratio):
    #total: get total instances of every class
    total_instances={}
    classes = labels.keys()
    for cls in classes:
        total_instances[cls] = 0 
        for image_json_pair in image_json_pairs:
            one_file_obj = image_json_pair[3]
            total_instances[cls] = total_instances[cls] + one_file_obj[cls]
    #get train files according total/ratio
    train_files = {}
    for cls in classes:
        train_files[cls] = []
        cls_train_instances = 0 
        for image_json_pair in image_json_pairs:
            one_file_obj = image_json_pair[3]
            cls_train_instances = cls_train_instances + one_file_obj[cls]
            train_files[cls].append(image_json_pair)
            if cls_train_instances > (int)(total_instances[cls]*ratio):
                break
    return train_files

def split_val_files(image_json_pairs, train_files):
    val_files = []
    for image_json_pair in image_json_pairs:
        val_file = True
        for cls, cls_files in train_files.items():
            for cls_file in cls_files:
                if image_json_pair[0] == cls_file[0]:
                    val_file = False
        if val_file :
            val_files.append(image_json_pair)
    return val_files



def copy_train_files(train_files, train_path):
    image_path = train_path+'/images'
    json_path   = train_path+'/labels'
    os.makedirs(image_path)
    os.makedirs(json_path)
    for cls, cls_files in train_files.items():
        for one_file in cls_files:
            shutil.copy(one_file[1], image_path)
            shutil.copy(one_file[2], json_path)

def copy_val_files(val_files, val_path):
    image_path = val_path+'/images'
    json_path   = val_path+'/labels'
    os.makedirs(image_path)
    os.makedirs(json_path)
    for one_file in val_files:
        shutil.copy(one_file[1], image_path)
        shutil.copy(one_file[2], json_path)

def convert(w, h , points):
    bb = []
    for point in points:
        bb.append(point[0]*1.0/w)
        bb.append(point[1]*1.0/h)
    return bb

def json_to_txt(image_json_pairs, labels, path):
    classes = labels.keys()
    for image_json_pair in image_json_pairs:
        json_file = image_json_pair[2]
        in_file = open(json_file, 'r')
        out_file = open(path+'/'+image_json_pair[0].split('.')[0]+'.txt', 'w')
        data = json.load(in_file)
        w = data['imageWidth']
        h = data['imageHeight']
        for obj in data['shapes']:
            cls = obj['label']
            if cls not in classes :
                print('Warning:class name ',cls, ' is not described in class-name pairs')  
                continue
            cls_id = labels[cls] 
            points = obj['points']
            bb = convert(w, h, points)
            out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

#summary information:
#total images: xxx,  train images:xxx, ratio:90%, val images:xxx, ratio:%10
#fireworks:total instances:xxx, train:xxxx, ratio:xx%, val:xxx, ratio:90%
#smoke    :total instances:xxx, train:xxxx, ratio:xx%, val:xxx, ratio:90%
def do_summary(image_xml_pairs, val_files, class_id_pairs, savedir):
    out_file = open(savedir+'/summary.txt', 'w')
    out_file.write('summary:\n')
    out_file.write('------------------------------------\n')
    out_file.write('total images:'+str(len(image_xml_pairs))+',train:'+str(len(image_xml_pairs)-len(val_files))+',ratio:'+\
            str(round( (len(image_xml_pairs)-len(val_files))/len(image_xml_pairs), 2))+\
            ',val:'+str(len(val_files))+',ratio:'+str(round(len(val_files)/len(image_xml_pairs),2)))
    out_file.write('\n')
    classes = class_id_pairs.keys()
    total_instances = {}
    for cls in classes:
        total_instances[cls] = 0
        for image_xml_pair in image_xml_pairs:
            total_instances[cls] = total_instances[cls] + image_xml_pair[3][cls]
    val_instances = {}
    for cls in classes:
        val_instances[cls] = 0
        for image_xml_pair in val_files:
            val_instances[cls] = val_instances[cls] + image_xml_pair[3][cls]
    train_instances = {}
    for cls in classes:
        train_instances[cls] = total_instances[cls] - val_instances[cls]

    for cls in classes:
        out_file.write(cls+':'+'total instances:'+str(total_instances[cls])+',train:'+str(train_instances[cls])+',ratio:'+\
                str(round( train_instances[cls]/total_instances[cls], 2))+',val:'+str(val_instances[cls])+',ratio:'+\
                str(round( val_instances[cls]/total_instances[cls], 2)))
        out_file.write('\n')


def do_yaml(labels, savedir):
    
    yaml_data = {}
    yaml_data['path'] = os.path.abspath(savedir)
    yaml_data['train'] = 'train/images'
    yaml_data['val']   = 'val/images'
    yaml_data['test']  = ''
    names = []
    for name, id in labels.items():
        one_name = {}
        one_name[id] = name
        names.append(one_name)
    
    yaml_data['names'] = names

    try :
        f = open(savedir+'/data.yaml', 'w')
        yaml.dump(yaml_data, f)
    except BaseException as e:
        print(e)


if __name__ == "__main__":
    image_dir, json_dir, save_dir, train_ratio = parse_args()
    if image_dir=='' or json_dir=='' or save_dir =='':
        print('image_dir or json_dir or save_dir needed, pls see usage')
        exit(1)
    print('Your input:')
    print(f'    image_dir:{image_dir}')
    print(f'    json_dir:{json_dir}')
    print(f'    save_dir:{save_dir}')
    print(f'    train_ratio:{train_ratio}')

    #遍历image和json文件，得到image和json对，格式如下：
    #image_json_pairs: [[filename, image_path, json_path]]
    image_json_pairs = get_image_json_pairs(image_dir, json_dir)
    if len(image_json_pairs) == 0:
        print('read image/xml files error.')
        exit(1)

    #解析json文件得到对象的个数,格式如下：
    #image_json_pairs:[[filename, image_path, json_path,{'smoke':2, 'fireworks':2}]]
    image_json_pairs = get_obj_num(image_json_pairs, labels)

    #分割train和val样本
    #shuffle image_xml_pairs
    random.shuffle(image_json_pairs)
    #split the shuffled files
    #train_files:
    #{'smoke':[[filename, image_path, json_path, {'smoke':2, 'fireworks':1}]...]
    #  'fireworks':[[filename, image_path, json_path, {'smoke':1,'fireworks':1}]....]
    #}
    train_files = split_train_files(image_json_pairs, labels, train_ratio)

    #val_files:
    #[[filename, image_path, xml_path, {'smoke':2, 'fireworks':1}]...]
    val_files = split_val_files(image_json_pairs, train_files)

    train_path =  save_dir + '/train' 
    val_path  =  save_dir + '/val' 
    print("copy train files......")
    copy_train_files(train_files, train_path)
    print("copy val files......")
    copy_val_files(val_files, val_path)

    #json(labelme) to txt(yolo)
    #train
    print('generate txt files......')
    for cls, cls_files in train_files.items():
        json_to_txt(cls_files, labels, train_path+'/labels')
    #val
    json_to_txt(val_files, labels, val_path+'/labels')


    #do summary
    #generate summary.txt
    print("generate summary.txt")
    do_summary(image_json_pairs, val_files, labels,  save_dir)
    #generate data.yaml
    print("generate data.yaml will used by YOLO......")
    do_yaml(labels, save_dir)
    print('done.')



    
    















