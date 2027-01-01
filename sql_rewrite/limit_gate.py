"""A cost-weighted logistic boundary compiled to one ordered-prefix test."""
import math


def boundary(a,b,j,cb,la,lb,lz,n,k,params,weights):
    probe,cover,cluster,sort,order=params
    x=a*(probe+1+cover*(1-cluster*la))
    y=b*(probe+1+cover*(1-cb)*(1-cluster*lb))
    paths=(x,y,1+a*probe,1+b*probe)
    p=min(range(4),key=paths.__getitem__)
    w=weights
    # The classifier is affine in the rank depth d of the kth match. Depth
    # coefficients are constrained so reaching k later can never help.
    offset=(w[0]+w[1]*paths[p]+w[2]*j+w[3]*k/n+w[4]*a+w[5]*b+
            w[6]*min(a,b)+w[7]*cb+w[8]*min(j,k/n)+w[9]*j*math.log2(k+1))
    price=w[10]+w[11]*a+w[12]*(1-lz)+w[13]*b
    return p,offset,price


def choose(x,params,weights,m):
    a,b,j,bits,cb,la,lb,lz,n,k,desc=x
    p,offset,price=boundary(a,b,j,cb,la,lb,lz,n,k,params,weights)
    if offset<=0:
        return p
    if offset>price:
        return 4
    cut=math.ceil(m*offset/price)-1
    if cut/m*price>=offset:
        cut-=1
    elif (cut+1)/m*price<offset:
        cut+=1
    prefix=bits>>(m-cut) if desc else bits&((1<<cut)-1)
    return 4 if prefix.bit_count()>=math.ceil(k*m/n) else p
