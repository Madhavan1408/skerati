import time
import random
from typing import List,Optional,Tuple
import torch

from .node import SkipNode
from .constants import MAX_LEVEL,P_FACTOR,NEG_INF,POS_INF

class AdaptiveSkipList:
    """
    Probabilistic Skip List for KV-Cache token storage
    
    Tokens are ordered by their position in their position in the sequence
    theri level in the skip list reflects theri importance
    high importance -> high level -> harder to evict
    low importance -> low level

    """
    def __init__(self,max_level:int =MAX_LEVEL,p:float=P_FACTOR):
        self.max_level :int = max_level
        self.p :float =p
        self.level =0
        self.size=0
        
        self.head=SkipNode(token_id=-1,level=max_level,position=-999999)
        self.tail=SkipNode(token_id=-1,level=max_level,position=999999)
        
        for i in range(max_level+1):
            self.head.forward[i]=self.tail
        
        self.total_memory_bytes=0
        
    def _random_level(self) -> int:
        """
        coin flip generation 
        start at level 0 .flip coin with probability p
        if heads -> goes up one level. Repeat untill tails or max_Level
        """
        level=0
        while random.random() <self.p and level < self.max_level:
            level+=1
        return level
    def _find_update_array(self,position:int)-> List[Optional[SkipNode]]:
        update=[None]*(self.max_level+1)
        current=self.head
        
        for i in range(self.level,-1,-1):
            while(current.forward[i] is not None and current.forward[i].position<position):
                current=current.forward[i]
            update[i]=current
        return update
    def search(self,position:int) -> Optional[SkipNode]:
        """
        Search for a node by token position. O(logn) average
        retruns the node if found. None otherwise
        """
        
        current=self.head
        for i in range(self.level,-1,-1):
            while current.forward[i] is not None and current.forward[i].position<position:
                current=current.forward[i]
        current=current.forward[0]
        if current is not None and current.poistion==position:
            return current
        return None
        