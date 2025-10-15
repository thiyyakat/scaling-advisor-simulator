"""
This module simulates pod scheduling and node scaling for Kubernetes clusters.
It supports different scheduling strategies (bin-packing, balanced) and 
scaling strategies (least-cost).
"""


#scheduler behaving strange: number of unscheduled pods that can go onto an instance seems to be increasing every round. Why?

import copy
import json
import math
import uuid
from typing import Dict, List, Tuple, Optional

import numpy as np
import logging  


# Constants
CONSTANT_DISTRIBUTION = "CONSTANT"
NORMAL_DISTRIBUTION = "NORMAL"
RANDOM="RANDOM"
MAX_SCORE = 10

logging.basicConfig(level=logging.INFO)

class Pod:
    """Represents a Kubernetes pod (currently unused in simulation)."""
    
    def __init__(self, cpu: float, memory: float, constraints: Optional[Dict] = None):
        """
        Initialize a Pod.
        
        Args:
            cpu: CPU requirement
            memory: Memory requirement in GB
            constraints: Optional scheduling constraints
        """
        self.name = str(uuid.uuid4())
        self.cpu = cpu
        self.memory = memory
        self.constraints = constraints or {}

class InstanceType:
    """Represents a cloud instance type with its specifications and pricing."""
    
    def __init__(self, name: str, cpu_capacity: float, memory_capacity: float, price: float):
        """
        Initialize an InstanceType.
        
        Args:
            name: Instance type name (e.g., 'm5.large')
            cpu_capacity: Number of vCPUs
            memory_capacity: Memory in GB
            price: Hourly price for the instance
        """
        self.name = name
        self.cpu_capacity = cpu_capacity
        self.memory_capacity = memory_capacity
        self.price = price


class Node:
    """Represents a compute node in the cluster."""
    
    def __init__(self, instance_type: InstanceType):
        """
        Initialize a Node.
        
        Args:
            instance_type: The InstanceType for this node
        """
        self.instance_type = instance_type
        self.cpu_usage = 0.0
        self.memory_usage = 0.0
        self.name = f"{self.instance_type.name}-{uuid.uuid4()}"
    
    def can_fit(self, pod: Pod) -> bool:
        """
        Check if a pod can fit on this node.
        
        Args:
            pod: Pod specification with 'cpu' and 'memory' requirements
            
        Returns:
            True if the pod can fit, False otherwise
        """
        cpu_available = self.instance_type.cpu_capacity - self.cpu_usage
        memory_available = self.instance_type.memory_capacity - self.memory_usage
        
        return (pod.cpu <= cpu_available and 
                pod.memory <= memory_available)
    
    def schedule_pod(self, pod:Pod) -> None:
        """
        Schedule a pod on this node.
        
        Args:
            pod: Pod specification to schedule
        """
        self.cpu_usage += pod.cpu
        self.memory_usage += pod.memory
    
    def total_requested_resources(self, pod: Pod) -> Dict[str, float]:
        """
        Calculate total resources if pod were scheduled.
        
        Args:
            pod: Pod specification
            
        Returns:
            Dictionary with projected total 'cpu' and 'memory' usage
        """
        return {
            "cpu": pod.cpu + self.cpu_usage,
            "memory": pod.memory + self.memory_usage
        }

class Assignment:
    """Represents the assignment of a pod to a node"""
    def __init__(self,pod:Pod,node:Node):
        """Initialize assignment with pod and node"""
        self.pod=pod
        self.node=node
    
    def log(self):
        logging.info(f"Pod:{self.pod.name} (cpu:{self.pod.cpu}, memory:{self.pod.memory},) --> {self.node.name}:{self.node.instance_type.name}")


class VirtualCluster:
    """Represents a virtual cluster with nodes and pods assigned to them. It also has unscheduled pods"""
    
    def __init__(self, existing_nodes: List[Node], existing_assignments: List[Assignment]):
        """Initialize VirtualCluster with nodes and assignments."""
        self.nodes = existing_nodes
        self.assignments = existing_assignments
    
    def add_node(self, node: Node) -> None:
        """Add a node to the cluster."""
        self.nodes.append(node)
    
    def add_assignments(self, assignments: List[Assignment]) -> None:
        """Add pod assignments."""
        if not self.assignments:
            self.assignments=assignments
        elif assignments:
            self.assignments+=assignments
    
    def print_assignments(self) -> None:
        """Print all assignments."""
        print(self.assignments)
        
    def __str__(self):
        s="Cluster State:\n Nodes:"
        for node in self.nodes:
           s+= node.name+","+node.instance_type.name
        s+="\nAssignments:\n"
        for assignment in self.assignments:
            s+="\n"+assignment.pod.name,"-->",assignment.node.name
        return s
    
    def remove_node(self,node:Node):
        new_assignments=[]
        for n in self.nodes:
            if n.name==node.name:
                self.nodes.remove(n)
                break   
        for assignment in self.assignments:
            if assignment.node.name!=node.name:
                new_assignments.append(assignment)
        self.assignments=new_assignments

    


class Scheduler:
    """Handles pod scheduling using different strategies."""
    
    def __init__(self, strategy: str):
        """
        Initialize a Scheduler.
        
        Args:
            strategy: Scheduling strategy ('bin-packing' or 'balanced')
        """
        self.strategy = strategy
        self.strategy_map = {
            "bin-packing": self.bin_packing_score,
            "balanced": self.balanced_score
        }
    
    def bin_packing_score(self, requested: Dict[str, float], node: Node) -> int:
        """
        Calculate bin-packing score (prefers fuller nodes).
        
        Args:
            requested: Requested resources including current usage
            node: Target node
            
        Returns:
            Score value (higher is better)
        """
        cpu_percent = (requested["cpu"] * 100) / node.instance_type.cpu_capacity
        memory_percent = (requested["memory"] * 100) / node.instance_type.memory_capacity
        return int((cpu_percent + memory_percent) / 2)
    
    def balanced_score(self, requested: Dict[str, float], node: Node) -> int:
        """
        Calculate balanced score (prefers balanced CPU/memory usage).
        
        Args:
            requested: Requested resources including current usage
            node: Target node
            
        Returns:
            Score value (higher is better)
        """
        cpu_ratio = requested["cpu"] / node.instance_type.cpu_capacity
        memory_ratio = requested["memory"] / node.instance_type.memory_capacity
        balance_factor = 1 - abs(cpu_ratio - memory_ratio) / 2
        return int(balance_factor * MAX_SCORE)
    
    def schedule_pods(self, unscheduled_pods: List[Dict], nodes: List[Node], is_virtual:bool=False) -> Tuple[List[Dict], List[Dict]]:
            """
            Schedule pods onto available nodes.
            
            Args:
                pods: List of pod specifications to schedule
                nodes: List of available nodes
                
            Returns:
                Tuple of (scheduled_pods, unscheduled_pods)
            """
            scheduled_assignments = []
            new_unscheduled_pods=[]
            
            for pod in unscheduled_pods:
                logging.debug(f"Trying to schedule pod:{pod.name}")
                max_score = -1
                preferred_node = None
                
                for node in nodes:
                    if node.can_fit(pod):
                        score = self.strategy_map[self.strategy](
                            node.total_requested_resources(pod), 
                            node
                        )
                        if score > max_score:
                            max_score = score
                            preferred_node = node
                
                if preferred_node is not None:
                    logging.debug(f"pod:{pod.name} scheduled on: {preferred_node.name},{preferred_node.instance_type.name}")
                    preferred_node.schedule_pod(pod)
                    scheduled_assignments.append(Assignment(pod,preferred_node))
                    if not is_virtual:
                        logging.debug(f"{pod.name} (cpu:{pod.cpu},mem:{pod.memory}) --> {preferred_node.name}")
                else:
                    new_unscheduled_pods.append(pod)
            logging.debug(f"{is_virtual}, Unscheduled pods at end of scheduler:{len(new_unscheduled_pods)}")
            return scheduled_assignments, new_unscheduled_pods


class Score:
    """Represents a scaling decision score."""
    
    def __init__(self,instance_type: InstanceType, assignments: List[Assignment] = None,  score: float = 0):
        """
        Initialize a Score.
        
        Args:
            pods: List of pods that would be scheduled
            instance_type: Instance type for scaling
            score: Score value for this scaling decision
        """
        self.assignments = assignments or []
        self.instance_type = instance_type
        self.score = score


class ScalingAdvisor:
    """Provides scaling recommendations based on unscheduled pods."""
    
    def __init__(self, strategy: str, instance_types: Dict[str, InstanceType], 
                 weights: Dict[str, float]): # type: ignore
        """
        Initialize a ScalingAdvisor.
        
        Args:
            strategy: Scaling strategy (e.g., 'least-cost')
            instance_types: Available instance types
            weights: Resource weights for scoring
        """
        self.strategy = strategy
        self.instance_types = instance_types
        self.weights = weights
    
    def least_cost_scoring(self, assignments: List[Assignment]) -> Score:
        """
        Calculate least-cost score for scheduling pods on an instance type.
        
        Args:
            pods: Pods to schedule
            instance_type: Target instance type
            
        Returns:
            Score object with calculated score
        """
        total_nru = 0
        for assignment in assignments:
            pod=assignment.pod
            total_nru += (pod.cpu * self.weights["cpu"] + 
                         pod.memory * self.weights["memory"])
        instance_price=assignment.node.instance_type.price
        score_value = total_nru / instance_price if instance_price > 0 else 0
        return Score(assignment.node.instance_type,assignments,score_value)

    def _get_allocatable(self,instance_type: InstanceType)->float:
        return instance_type.cpu_capacity*self.weights["cpu"]+instance_type.memory_capacity*self.weights["memory"]
    
    def select_node_score(self,node_scores: List[Score])-> Score:
        """
        Returns score with instance type that has largest allocatable.
        
        Args:
            node_scores: list of node scores that have the same score

        Returns:
            Score object with instance type having highest allocatable
        
        """
        max_score=Score(None)
        max_alloc=0
        for score in node_scores:
            alloc=self._get_allocatable(score.instance_type)
            if max_alloc<alloc:
                max_alloc=alloc
                max_score=score
        return max_score
    
    def scale_up(self, cluster: VirtualCluster, unscheduled_pods: List[Pod]) -> List[Score]:
        """
        Recommend nodes to scale up given a cluster
        
        Args:
            unscheduled_pods: List of pods that couldn't be scheduled
            
        Returns:
            List of Score objects representing scaling recommendations
        """
        advice = []
        scheduler = Scheduler("bin-packing")
        unscheduled_pods_copy=[up for up in unscheduled_pods]
        
        cluster_copy=copy.deepcopy(cluster)
        while unscheduled_pods_copy:
            winning_scores=[]
            max_score = Score(None)
            
            for instance_type_name in self.instance_types:
                logging.debug(f"Scaling up:{instance_type_name}")
                scaled_up_virt_node = Node(self.instance_types[instance_type_name])
                cluster_copy.add_node(scaled_up_virt_node)
                scheduled_assignments,_ = scheduler.schedule_pods(
                    unscheduled_pods_copy, 
                    cluster_copy.nodes,
                    is_virtual=True
                )
                
                if scheduled_assignments: 
                    score = self.least_cost_scoring(scheduled_assignments)
                    logging.debug(f"Score:{score.score}")
                    if max_score.score < score.score:
                        max_score=score
                        winning_scores=[score]
                    elif max_score.score==score.score:
                        winning_scores.append(score)
                cluster_copy.remove_node(scaled_up_virt_node)

            if len(winning_scores)> 0:
                winner=self.select_node_score(winning_scores)
                advice.append(winner)
                scaled_up_node=Node(winner.instance_type)
                for assignment in winner.assignments:
                    scaled_up_node.schedule_pod(assignment.pod)
                cluster_copy.add_node(scaled_up_node)
                cluster_copy.add_assignments(winner.assignments)
                new_unscheduled_pods_copy=[]
                #update unscheduled pods:
                for up in unscheduled_pods_copy:
                    scheduled=False
                    for assignment in winner.assignments:
                        if up.name==assignment.pod.name:
                            scheduled=True
                            break
                    if not scheduled:
                        new_unscheduled_pods_copy.append(up)
                unscheduled_pods_copy=new_unscheduled_pods_copy
                
            
            else:
                logging.debug(f"max score is:{max_score.score} no further scale ups possible")
                break

        return advice


class Simulator:
    """Main simulator for pod scheduling and cluster scaling."""
    
    def __init__(self, scheduling_strategy: str, scaling_strategy: str, 
                 weights: Dict[str, float], existing_nodes: Dict[str, int],
                 instance_types_path: str, num_pods: int, distribution: str,
                 cpu: float = 1, memory: float = 1,scale=1):
        """
        Initialize the Simulator.
        
        Args:
            scheduling_strategy: Strategy for pod scheduling
            scaling_strategy: Strategy for node scaling
            weights: Resource weights for cost calculations
            existing_nodes: Initial nodes by instance type
            instance_types_path: Path to JSON file with instance type data
            num_pods: Number of pods to generate
            distribution: Distribution type for pod resources
            cpu: CPU requirement for pods (mean for normal distribution)
            memory: Memory requirement for pods (mean for normal distribution)
        """
        self.scheduler = Scheduler(scheduling_strategy)
        self.instance_types = self._load_instance_types(instance_types_path)
        self.cluster=VirtualCluster(self._generate_nodes(existing_nodes),None)
        self.total_cost = 0
        self.scale_ups = []
        self.assignments = []
        self.weights = weights
        self.scaling_advisor = ScalingAdvisor(
            scaling_strategy, 
            self.instance_types, 
            self.weights
        )
        self.unscheduled_pods=self._generate_pods(num_pods, distribution, cpu, memory,scale)
        
        
    def _load_instance_types(self, path: str) -> Dict[str, InstanceType]:
        """
        Load instance types from JSON file.
        
        Args:
            path: Path to JSON file
            
        Returns:
            Dictionary mapping instance type names to InstanceType objects
        """
        instance_types = {}
        with open(path, 'r') as f:
            data = json.load(f)
            
        for instance_type in data["results"]:
            name = instance_type["instance_type"]
            if name.split(".")[0] not in ["m5","m5a","m5ad","m5d","m5dn","m5n","m5zn","m6a","m6g","m6gd","m6i","m6id","m6idn","m6in","m7a","m7g","m7gd","c5","c6","c7i", "c7g", "c7a","c6i", "c6g", "c6a", "c5","c5a","r7i","r7g", "r7a", "r6i", "r6g","r6a", "r5", "r5a","c7gd","c6gd","c5d","t4g"]:
                continue
            cpu = instance_type["vcpu"]
            memory = instance_type["memory"]
            price = float(instance_type["list_price"]["pay_as_you_go"]) / 30.0
            instance_types[name] = InstanceType(name, cpu, memory, price)
        
        return instance_types
    
    def _generate_nodes(self, existing_nodes: Dict[str, int]) -> List[Node]:
        """
        Generate initial nodes.
        
        Args:
            existing_nodes: Dictionary mapping instance types to counts
            
        Returns:
            List of Node objects
        """
        nodes = []
        for instance_type_name, count in existing_nodes.items():
            for _ in range(count):
                nodes.append(Node(self.instance_types[instance_type_name]))
        return nodes
    
    def _generate_pods(self, num: int, distribution: str, 
                      cpu: float = 1, memory: float = 1,scale=1) -> List[Dict]:
        """
        Generate pod specifications.
        
        Args:
            num: Number of pods to generate
            distribution: Distribution type (CONSTANT or NORMAL)
            cpu: CPU requirement (or mean for normal distribution)
            memory: Memory requirement (or mean for normal distribution)
            
        Returns:
            List of pod specifications
        """
        pods = []
        rng = np.random.default_rng(seed=42)
        if distribution == CONSTANT_DISTRIBUTION:
            pods=[Pod(cpu,memory) for _ in range(num)]
        
        elif distribution == NORMAL_DISTRIBUTION:
            cpu_requests = rng.normal(loc=cpu, scale=scale, size=num)
            mem_requests = rng.normal(loc=memory, scale=scale, size=num)
            pods=[Pod(max(0.1, cpu_requests[i]),max(0.1, mem_requests[i])) for i in range(num) ]

        elif distribution== RANDOM:
            cpu_requests=rng.uniform(0.1,cpu,size=num)
            mem_requests=rng.uniform(0.1,memory,size=num)
            pods=[Pod(cpu_requests[i],mem_requests[i]) for i in range(num) ]

        return pods
    
    def run_simulation(self) -> None:
        """Run the scheduling simulation."""
        while True:
            if  len(self.unscheduled_pods)==0:
                logging.info(f"\nAll {len(scheduled_assignments)} pods successfully scheduled!")
                break

            scheduled_assignments, self.unscheduled_pods = self.scheduler.schedule_pods(
                self.unscheduled_pods, 
                self.cluster.nodes
            )
            self.cluster.add_assignments(scheduled_assignments)
            
            if self.unscheduled_pods:
                logging.info("Need to scale up. Unscheduled pods present.")
                logging.info(f"Number of unscheduled pods: {len(self.unscheduled_pods)}")
                scaling_advice = self.scaling_advisor.scale_up(self.cluster,self.unscheduled_pods)
                if not scaling_advice:
                    logging.info("No more scale ups possible")    
                    break
                logging.info("Scaling recommendations:")
                for i, advice in enumerate(scaling_advice, 1):
                    self.total_cost+=advice.instance_type.price
                    logging.info(f"{i}. Add {advice.instance_type.name} (Score: {advice.score:.2f}, "
                            f"Pods: {len(advice.assignments)}, Price: {advice.instance_type.price})")
                    logging.info("Assignment expected by Scaling-advisor:")
                    for assignment in advice.assignments:
                        print("Node:",advice.instance_type.name,"Pod:",assignment.pod.name )
                    self.cluster.add_node(Node(advice.instance_type))
        logging.info(f"Total cost incurred:{self.total_cost}")
        return self.total_cost
        



    
# Main execution
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Configuration
    scheduling_strategy = "bin-packing"
    scaling_strategy = "least-cost"
    resource_weights = {"cpu": 1, "memory": 0}
    
    initial_nodes={}
    instance_types_file = "test_data.json"
    
    # single run 
    # Run simulation
    sim = Simulator(
        scheduling_strategy=scheduling_strategy,
        scaling_strategy=scaling_strategy,
        weights=resource_weights,
        existing_nodes=initial_nodes,
        instance_types_path=instance_types_file,
        num_pods=10,
        distribution=CONSTANT_DISTRIBUTION,
        cpu=1,
        memory=1
       
    )
    
    total_price=sim.run_simulation()
    print("total_price:",total_price)

    # # Multiple runs
    # pod_cpus=[0.1,0.5,1,2,3,4]
    # pod_memories=[0.1,0.2,0.5,1,2,4]
    # scale=3
    # resource_weights = {"cpu": 1, "memory": 1}
    # # cpu_weights=[0.1,0.5,1,2,3,4,5,6,7,8,9,10,20,30,40,50,100]
    # cpu_weights=[1]
    # initial_nodes = {}
    # # instance_types_file = "/Users/I749592/projects/scorer/code/simulation/sample.json"
    # instance_types_file = "/Users/I749592/projects/scorer/code/simulation/aws_pricing_eu-central-1.json"
    # num_pods = 100
    # for pod_cpu in pod_cpus:
    #     for pod_memory in pod_memories:
    #         for weight in cpu_weights:
    #             resource_weights = {"cpu": weight, "memory": 0}

    #             # Run simulation
    #             sim = Simulator(
    #                 scheduling_strategy=scheduling_strategy,
    #                 scaling_strategy=scaling_strategy,
    #                 weights=resource_weights,
    #                 existing_nodes=initial_nodes,
    #                 instance_types_path=instance_types_file,
    #                 num_pods=num_pods,
    #                 distribution=NORMAL_DISTRIBUTION,
    #                 cpu=pod_cpu,
    #                 memory=pod_memory,
    #                 scale=scale
    #             )
                
    #             total_price=sim.run_simulation()
    #             print(pod_cpu,",",pod_memory,",",resource_weights["cpu"],",",resource_weights["memory"],",",total_price)