import sys; sys.path.insert(0,'C:/Users/you/WarRoom_v7_loader/tests'); sys.path.insert(0,'C:/Users/you/WarRoom_v7_loader')
import test_hist_split as T, torch
if __name__=="__main__":
    parent,net,data,cfg=T._setup(); b,w,r=T._batch(data,0)
    lp,op=T._outputs(parent,b,w,r); ls,os_=T._outputs(net,b,w,r)
    print(sorted(op.keys()))
    P=T.PROD
    pp=torch.softmax(lp,1); ps=torch.softmax(ls,1)
    print("prod mass parent",pp[:,P].sum(1)[:4],"split",ps[:,P].sum(1)[:4])
    print("alloc parent",(pp[:,P]/pp[:,P].sum(1,keepdim=True))[:3],"split",(ps[:,P]/ps[:,P].sum(1,keepdim=True))[:3])
    print("tmpl max diff",(op["tmpl"]-os_["tmpl"]).abs().max())
