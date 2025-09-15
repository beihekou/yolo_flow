# -*- coding: utf-8 -*-

import xml.etree.ElementTree as ET
import pickle
import os
from os import listdir, getcwd
from os.path import join
import shutil
import argparse
import yaml
import random

#author：xja@njit
#email：xjacqj@163.com
#ref doc: https://docs.ultralytics.com/zh/datasets/detect/

def opt_parse():
     parser = argparse.ArgumentParser()
     parser.add_argument('--image', required=True, type=str, help='path of the images')
     parser.add_argument('--xml', required=True, type=str, help='path of the xmls')
     parser.add_argument('--ratio', type=float, default=0.9, help='ratio of train samples, default is 0.9 ')
     parser.add_argument('--savedir', type=str, default='.', help='path to save the splited train/val files, default is .')
     opt = parser.parse_args()
     if opt.image =='' or opt.xml=='' :
         parser.print_help()
         return '','','',0.9,'.'
     else:
         return opt.image, opt.xml, opt.ratio, opt.savedir


def get_image_xml_pairs(image_path, xml_path):
    try:
        image_xml_pairs = []
        image_files = []
        image_files_with_path = []
        for root, dirs, files in os.walk(image_path):
            for one_file in files:
                path = os.path.join(root, os.path.basename(one_file))
                if path.endswith('.jpg'):
                    image_files.append(os.path.basename(one_file))
                    image_files_with_path.append(path)
        xml_files = []
        xml_files_with_path = []
        for root, dirs, files in os.walk(xml_path):
            for one_file in files:
                path = os.path.join(root, os.path.basename(one_file))
                if path.endswith('.xml'):
                    xml_files.append(os.path.basename(one_file))
                    xml_files_with_path.append(path)
        #match image_files and xml_files
        for i in range(len(image_files)):
            for j in range(len(xml_files)):
                if image_files[i].split('.')[0] == xml_files[j].split('.')[0]:
                    image_xml_pairs.append([image_files[i], image_files_with_path[i], xml_files_with_path[j]])
                    break
        return image_xml_pairs
    except BaseException as e:
        print(e)
        return []

def get_obj_num(image_xml_pairs, class_id_pairs):
    classes = class_id_pairs.keys()
    for image_xml_pair in image_xml_pairs:
        xml_file = image_xml_pair[2]
        try :
            with open(xml_file, 'r', encoding='utf-8') as f:
                xml_obj_num = {}
                for cls in classes:
                    xml_obj_num[cls] = 0
                tree=ET.parse(f)
                root = tree.getroot()
                for obj in root.iter('object'):
                    difficult = obj.find('difficult').text
                    cls = obj.find('name').text
                    if cls not in classes or int(difficult)==1:
                        continue
                    xml_obj_num[cls] = xml_obj_num[cls] + 1
                image_xml_pair.append(xml_obj_num)
        except BaseException as e:
            print(e)
    return image_xml_pairs

def split_train_files(image_xml_pairs, class_id_pairs, ratio):
    #total: get total instances of every class
    total_instances={}
    classes = class_id_pairs.keys()
    for cls in classes:
        total_instances[cls] = 0 
        for image_xml_pair in image_xml_pairs:
            one_file_obj = image_xml_pair[3]
            total_instances[cls] = total_instances[cls] + one_file_obj[cls]
    #get train files according total/ratio
    train_files = {}
    for cls in classes:
        train_files[cls] = []
        cls_train_instances = 0 
        for image_xml_pair in image_xml_pairs:
            one_file_obj = image_xml_pair[3]
            cls_train_instances = cls_train_instances + one_file_obj[cls]
            train_files[cls].append(image_xml_pair)
            if cls_train_instances > (int)(total_instances[cls]*ratio):
                break
    return train_files

def split_val_files(image_xml_pairs, train_files):
    val_files = []
    for image_xml_pair in image_xml_pairs:
        val_file = True
        for cls,cls_files in train_files.items():
            for cls_file in cls_files:
                if image_xml_pair[0] == cls_file[0]:
                    val_file = False
        if val_file :
            val_files.append(image_xml_pair)
    return val_files

def copy_train_files(train_files, train_path):
    image_path = train_path+'/images'
    xml_path   = train_path+'/labels'
    os.makedirs(image_path)
    os.makedirs(xml_path)
    for cls,cls_files in train_files.items():
        for one_file in cls_files:
            shutil.copy(one_file[1], image_path)
            shutil.copy(one_file[2], xml_path)

def copy_val_files(val_files, val_path):
    image_path = val_path+'/images'
    xml_path   = val_path+'/labels'
    os.makedirs(image_path)
    os.makedirs(xml_path)
    for one_file in val_files:
        shutil.copy(one_file[1], image_path)
        shutil.copy(one_file[2], xml_path)


def convert(size, box):
    dw = 1./(size[0])
    dh = 1./(size[1])
    x = (box[0] + box[1])/2.0 
    y = (box[2] + box[3])/2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x,y,w,h)


def xml_to_txt(image_xml_pairs,class_id_pairs, path):
    classes = class_id_pairs.keys()
    for image_xml_pair in image_xml_pairs:
        xml_file = image_xml_pair[2]
        #print(xml_file)
        in_file = open(xml_file, 'r', encoding='utf-8')
        out_file = open(path+'/'+image_xml_pair[0].split('.')[0]+'.txt', 'w')
        tree=ET.parse(in_file)
        root = tree.getroot()
        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)
        for obj in root.iter('object'):
            difficult = obj.find('difficult').text
            cls = obj.find('name').text
            if cls not in classes or int(difficult)==1:
                print('Warning:class name ',cls, ' is not described in class-name pairs')  
                continue
            cls_id = class_id_pairs[cls] 
            xmlbox = obj.find('bndbox')
            #b是每个Object中，一个bndbox上下左右像素的元组
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert((w,h), b)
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



if __name__ == '__main__':
    image_path, xml_path, ratio, savedir = opt_parse()
    if image_path=='' or xml_path=='' :
        print('please see usage')
        exit(1)
    class_id_pairs =  {
        "wear": 0,
        "nowear": 1
        #"concrete_pour_truck":1,
        #"excavator":2
    }
    if len(class_id_pairs) == 0:
        print('id:class in yaml is empty or yaml file error')
        exit(1)
    #image_xml_pairs: [[filename, image_path, xml_path]]
    image_xml_pairs = get_image_xml_pairs(image_path, xml_path)
    if len(image_xml_pairs) == 0:
        print('read image/xml files error.')
        exit(1)
    #get objs from xml files
    #image_xml_pairs:[[filename, image_path, xml_path,{'smoke':2, 'fireworks':2}]]
    image_xml_pairs = get_obj_num(image_xml_pairs, class_id_pairs)
    #split train/val samples
    #shuffle image_xml_pairs
    random.shuffle(image_xml_pairs)
    #split the shuffled files
    #train_files:
    #{'smoke':[[filename, image_path, xml_path, {'smoke':2, 'fireworks':1}]...]
    #  'fireworks':[[filename, image_path, xml_path, {'smoke':1,'fireworks':1}]....]
    #}
    train_files = split_train_files(image_xml_pairs, class_id_pairs, ratio)
    #val_files:
    #[[filename, image_path, xml_path, {'smoke':2, 'fireworks':1}]...]
    val_files = split_val_files(image_xml_pairs, train_files)

    train_path =  savedir + '/train' 
    val_path  =  savedir + '/val' 
    print("copy train files......")
    copy_train_files(train_files, train_path)
    print("copy val files......")
    copy_val_files(val_files, val_path)

    #xml(pascalVOC) to txt(yolo)
    #train
    print('generate txt files......')
    for cls, cls_files in train_files.items():
        xml_to_txt(cls_files, class_id_pairs, train_path+'/labels')
    #val
    xml_to_txt(val_files, class_id_pairs, val_path+'/labels')
    #do summary
    #summary.txt
    print("generate summary.txt")
    do_summary(image_xml_pairs, val_files, class_id_pairs,  savedir)
    #generate data.yaml
    print("generate data.yaml will used by YOLO......")
    do_yaml(class_id_pairs, savedir)
    print('Done')










