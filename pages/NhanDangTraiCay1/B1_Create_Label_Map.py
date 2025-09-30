labels = [{'name':'VuSua', 'id':1}, {'name':'ThanhLong', 'id':2}]

ANNOTATION_PATH = 'Tensorflow/workspace/annotations'

with open(ANNOTATION_PATH + '/label_map.pbtxt', 'w') as f:
    for label in labels:
        f.write('item { \n')
        f.write('\tname:\'{}\'\n'.format(label['name']))
        f.write('\tid:{}\n'.format(label['id']))
        f.write('}\n')
