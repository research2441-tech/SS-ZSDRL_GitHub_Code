"""python dehaze.py input.jpg output.png [--weights ss_zsdrl_seed0.pt]"""
import argparse,cv2,numpy as np,torch,model
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--weights',default='ss_zsdrl_seed0.pt');a=p.parse_args()
m=model.load(a.weights);x=cv2.imread(a.input)[...,::-1].astype(np.float32)/255
with torch.no_grad():y=m.dehaze(torch.from_numpy(x.transpose(2,0,1).copy())[None])[0].permute(1,2,0).numpy()
cv2.imwrite(a.output,(y*255).round().astype(np.uint8)[...,::-1])
