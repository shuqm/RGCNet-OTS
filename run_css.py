import logging
import sys
from utils.utils import *
from methods.CSS import CSS
import pandas as pd

# 配置日志：同时输出到控制台和文件 training_debug.log
logger = logging.getLogger('training_debug')
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler('training_debug.log', mode='a', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s'))
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s'))
    logger.addHandler(fh)
    logger.addHandler(ch)
    # 强制写入初始启动行，确保文件被创建
    try:
        logger.info('=== STARTING run_css execution ===')
        with open('training_debug.log', 'a', encoding='utf-8') as _f:
            _f.write('=== STARTING run_css execution ===\n')
    except Exception:
        pass

# 保持 print 行为，同时写入 logger
_builtin_print = print
def print(*args, **kwargs):
    _builtin_print(*args, **kwargs)
    try:
        logger.info(' '.join(str(a) for a in args))
    except Exception:
        pass
# datasets = ['cifar', 'CUB', 'miniImagenet'] 
datasets = ['cifar'] 
classification_head = 'consne'

for dataset in datasets:
    print(dataset)
    # region parameters
    algorithm = 'css'  # protonet/matchingnet/relationnet
    model_name = 'ResNet18'  # Conv4/Conv6/ResNet10/ResNet18/ResNet34/ResNet50/ResNet101/ACmix_ResNet
    n_shot = 5 # number of labeled data in each class, same as n_support
    stop_epoch = -1
    pre_train_epoch = -1
    ssl_train_epoch = -1
    if_pre_train = True
    if_ssl_train = True
    if_meta_train = True
    if_test = True
    if 'Conv' in model_name:
        image_resize = (64, 64)
    else:
        image_resize = (64, 64)
    # endregion

    image_size = get_image_size(model_name=model_name, dataset=dataset)

    if stop_epoch == -1:
        stop_epoch = get_stop_epoch(algorithm=algorithm, dataset=dataset, n_shot=n_shot)
    if pre_train_epoch == -1:
        pre_train_epoch = stop_epoch
    if ssl_train_epoch == -1:
        ssl_train_epoch = stop_epoch
    checkpoint_dir = get_checkpoint_dir(algorithm=algorithm, model_name=model_name, dataset=dataset,
                                        train_n_way=train_n_way, n_shot=n_shot, addition='%f' % noise_rate)
    base_file, val_file = get_train_files(dataset=dataset)
    base_loader, val_loader = get_train_loader(algorithm=algorithm, image_size=image_size, base_file=base_file,
                                               val_file=val_file, train_n_way=train_n_way, test_n_way=test_n_way,
                                               n_shot=n_shot, noise_rate=noise_rate, val_noise=True,
                                               num_workers=0)


    def pre_train():
        print('Start pre-training!')
        model = CSS(model_dict[model_name], n_way=train_n_way, n_support=n_shot, use_cuda=use_cuda,
                    adaptation=adaptation, image_size=image_resize, classification_head=classification_head,
                    use_gcn=True, gcn_hidden_dim=512, gcn_k=5)
        # enable verbose per-batch logging for debugging
        model.verbose = True
        model.print_freq = 1
        if use_cuda:
            model = model.cuda()
        max_acc = 0
        loss1 = []
        acc1 = []
        for pre_epoch in range(0, 1): #pre_train_epoch
            model.train()
            avg_loss, loss= model.pre_train_loop(pre_epoch, base_loader, None)  # model are called by reference, no need to return
            loss = loss.tolist()
            loss1 =  loss1 + loss
            # loss1.expend(loss.numpy())
            if not os.path.isdir(checkpoint_dir):
                os.makedirs(checkpoint_dir)
            model.eval()
            acc, acc_all = model.pre_train_val_loop(val_loader, base_loader)
            acc_all = acc_all.tolist()
            acc1 = acc1 + acc_all
            print(f'Epoch {pre_epoch}: Loss = {avg_loss:.4f}, Accuracy = {acc:.4f}')
            if not os.path.isdir(checkpoint_dir):
                os.makedirs(checkpoint_dir)
            if acc > max_acc:  # for baseline and baseline++, we don't use validation here so we let acc = -1
                print('epoch:', pre_epoch, 'pre_train val acc:', acc, 'best!')
                max_acc = acc
                outfile = os.path.join(checkpoint_dir, 'pre_train_best.tar')
                torch.save({'epoch': pre_epoch, 'state': model.state_dict()}, outfile)
            if (pre_epoch % save_freq == 0) or (pre_epoch == stop_epoch - 1):
                outfile = os.path.join(checkpoint_dir, 'pre_train_{:d}.tar'.format(pre_epoch))
                torch.save({'epoch': pre_epoch, 'state': model.state_dict()}, outfile)
        
        # 保存损失函数和精度为XLSX格式
        loss_df = pd.DataFrame(loss1, columns=['Loss'])
        acc_df = pd.DataFrame(acc1, columns=['Accuracy'])
        loss_df.to_excel(r'loss1.xlsx', index=False)
        acc_df.to_excel(r'acc1.xlsx', index=False)
        print('Loss and accuracy saved to loss1.xlsx and acc1.xlsx')
        return model


   


    def test(phase='test'):
        print('Start testing!')
        model = CSS(model_dict[model_name], n_way=train_n_way, n_support=n_shot, use_cuda=use_cuda,
                    adaptation=adaptation, image_size=image_resize, classification_head=classification_head,
                    use_gcn=True, gcn_hidden_dim=512, gcn_k=5)
        if use_cuda:
            model = model.cuda()
        if phase == 'pre':
            modelfile = os.path.join(checkpoint_dir, 'pre_train_best.tar')
            assert modelfile is not None
            tmp = torch.load(modelfile)
            model.load_state_dict(tmp['state'])
        elif phase == 'ssl':
            modelfile = os.path.join(checkpoint_dir, 'ssl_train_best.tar')
            assert modelfile is not None
            tmp = torch.load(modelfile)
            model.load_state_dict(tmp['state'])
        elif phase == 'test':
            modelfile = get_best_file(checkpoint_dir)
            assert modelfile is not None
            tmp = torch.load(modelfile)
            model.load_state_dict(tmp['state'])

        loadfile = get_novel_file(dataset=dataset, split='novel')
        loadfile2 = get_novel_file(dataset=dataset, split='base')
        datamgr = SetDataManager(image_size, n_eposide=10, n_query=80, n_way=test_n_way, n_support=n_shot,
                                 noise_rate=0., num_workers=0)
        # datamgr2 = SetDataManager(image_size, n_eposide=20, n_query=70, n_way=test_n_way, n_support=n_shot,
        #                          noise_rate=0., num_workers=0)
        
        novel_loader = datamgr.get_data_loader(loadfile, aug=False)
        base_loader2 = datamgr.get_data_loader(loadfile2, aug=False)
        model.eval()
        if phase == 'pre':
            acc_mean, acc_std = model.pre_train_test_loop(novel_loader,base_loader2, return_std=True)
        elif phase == 'ssl':
            acc_mean, acc_std = model.ssl_test_loop(novel_loader, return_std=True)
        else:
            acc_mean, acc_std = model.test_loop(novel_loader, return_std=True)
        print('%d Test Acc = %4.2f%% +- %4.2f%%' % (test_iter_num, acc_mean, 1.96 * acc_std / np.sqrt(test_iter_num)))
        return model


    try:
        if if_pre_train:
            pre_train()
        if if_test:
            test('pre')
    except Exception as e:
        # 强制记录未捕获异常到日志文件
        try:
            logger.exception('Unhandled exception during run_css execution')
        except Exception:
            pass
        raise
    
