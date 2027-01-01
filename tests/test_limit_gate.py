import math,random,unittest
from sql_rewrite.cost_model import rank
from sql_rewrite.limit_gate import boundary,choose


class OrderedTests(unittest.TestCase):
    def test_compiled_prefix(self):
        rng=random.Random(83)
        m=64
        params=[8,4,.8,16.,2.]
        for _ in range(1200):
            bits=rng.getrandbits(m)
            a,b,la,lb,lz=[rng.random() for _ in range(5)]
            cb=rng.randrange(2)
            n=rng.randint(650,3500)
            k=rng.choice((3,8,50,100,500,2000))
            j=bits.bit_count()/m
            w=[rng.uniform(-1,1) for _ in range(10)]+[rng.random() for _ in range(4)]
            for desc in (True,False):
                v=(a,b,j,bits,cb,la,lb,lz,n,k,desc)
                p,o,s=boundary(a,b,j,cb,la,lb,lz,n,k,params,w)
                need=math.ceil(k*m/n)
                depth=rank(bits,need,desc,m)/m if bits.bit_count()>=need else 1.
                self.assertEqual(choose(v,params,w,m),4 if o>depth*s else p)

    def test_threshold_boundary(self):
        w=[.5]+[0.]*9+[1.]+[0.]*3
        for i in range(8):
            v=(.2,.5,.125,1<<i,0,.2,.1,.2,800,1,False)
            self.assertEqual(choose(v,[8,4,.8,16.,2.],w,8)==4,i<3)
