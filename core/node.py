import torch
from typing import Optional,List,Any

class SkipNode:
    """
    A Single node in the skip list 
    stores one token's id ,it's kv cache tensors and forward pointers
    forward[i]=next node at level i
    level=0 bottom (every node exists here)
    higher levels=express lanes
    """
    def __init__(
        self,
        token_id: int,
        level: int,
        key_tensor:Optional[torch.Tensor]=None,
        value_tensor: Optional[torch.Tensor]=None,
        position :int =0,
        ):
        
        self.token_id=token_id
        self.position=position
        self.key_tensor=key_tensor
        self.value_tensor=value_tensor
        self.important_score=1.0
        self.level=level
        self.access_count=0
        self.last_accessed_step=0
        
        self.forward:List[Optional["SkipNode"]]=[None]*(level+1)
        
    def memory_bytes(self) ->int:
        total=0
        if self.key_tensor is not None:
            total+=self.key_tensor.element_size()*self.key_tensor.nelement()
        if self.value_tensor is not None:
            total+=self.value_tensor.element_size()*self.value_tensor.nelement()
        return total
    def __repr__(self):
        return (f"Skipnode(pos={self.position}, token={self.token_id})")
      