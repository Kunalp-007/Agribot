from utils.rf_nb import train_rf_nb

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--train_dir',default='data/rf_train'); p.add_argument('--out',default='models'); args=p.parse_args(); print(train_rf_nb(args.train_dir,args.out))
