📖 使用方法

  参数顺序

  bash script.sh [nnodes] [node_rank] [master_addr] [master_port] [nproc_per_node]

  单机训练（8卡）- 使用默认值

  bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh

  或者明确指定：
  bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 1 0 10.96.11.2 29500 8

  多机训练（2台机器，每台8卡）

  在节点 0（主节点）执行：
  bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 2 0 10.96.11.2 29500 8

  在节点 1 执行：
  bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 2 1 10.96.11.2 29500 8

  部分参数使用默认值

  如果只想指定节点数和 rank，其他使用默认值：
  bash scripts/video/sft_qwen25_7b_textcot_userprompt.sh 2 0

  参数说明

  | 参数位置 | 参数名         | 说明                    | 默认值            |
  |----------|----------------|-------------------------|-------------------|
  | $1       | nnodes         | 总节点数                | 1                 |
  | $2       | node_rank      | 当前节点编号（从0开始） | 0                 |
  | $3       | master_addr    | 主节点IP地址            | 10.96.11.2        |
  | $4       | master_port    | 主节点端口              | 随机(20001-29999) |
  | $5       | nproc_per_node | 每节点GPU数量           | 8                 |

