from prep import *
from multiprocessing import get_context
if __name__=='__main__':
    from gemm_run import measure
    seeds=[dict.fromkeys(base),dict(base,config_index_bitwidth=None),
        dict(base,config_index_bitwidth=64,enable_lower_ldgstg=False),
        dict(base,use_async_copy=False,enable_async_copy=False,config_index_bitwidth=None,enable_lower_ldgstg=False),
        dict(base,use_async_copy=False,disable_vectorize=True,enable_async_copy=False),
        dict(base,disable_vectorize=True,config_index_bitwidth=None,enable_async_copy=False),
        dict(base,disable_thread_storage_sync=True,config_index_bitwidth=None,enable_lower_ldgstg=False)]
    with get_context('spawn').Pool(7) as pool:
        tasks=[pool.apply_async(precompile,(cfg,)) for cfg in seeds]
        for i in [0,1,2,6,5,3,4]:
            sig=tasks[i].get()
            measure(seeds[i],'seed')
