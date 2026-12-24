/* 由 index-v2.html 的 ROADMAPS 生成：中心=通识，中环=5 条主线，外环=19 个阶段 */

const CENTER = { x: 820.0, y: 556.0 };

const RING_OUTER = 332;

const RING_MID = 150;

const STATUS_THEME = { done: 'green', doing: 'blue', todo: 'gray' };

const STATUS_TEXT = { done: '已掌握', doing: '进行中', todo: '未学习' };

const TAGS = {
  "urgent": {
    "text": "急需巩固",
    "cls": "tag-orange"
  },
  "weak": {
    "text": "严重短板",
    "cls": "tag-blue"
  },
  "steady": {
    "text": "稳步提升",
    "cls": "tag-blue"
  },
  "good": {
    "text": "掌握良好",
    "cls": "tag-green"
  },
  "next": {
    "text": "进阶拓展",
    "cls": "tag-green"
  },
  "start": {
    "text": "尚未开始",
    "cls": "tag-gray"
  },
  "first": {
    "text": "优先学习",
    "cls": "tag-blue"
  }
};

const ROOT = {
  "id": "cann",
  "level": "center",
  "name": "通识 · CANN 基础",
  "status": "done",
  "icon": {
    "x": 788.0,
    "y": 524.0,
    "size": 64
  },
  "disc": {
    "x": 764.0,
    "y": 500.0,
    "size": 112
  },
  "keywords": "通识 cann 基础 入门 第一课"
};

const MIDS = [
  {
    "id": "mtrain",
    "name": "大模型训练",
    "status": "doing",
    "icon": {
      "x": 796.0,
      "y": 382.0
    },
    "disc": {
      "x": 784.0,
      "y": 370.0
    },
    "order": [
      "train-s2",
      "train-s3",
      "train-s4",
      "train-s5"
    ],
    "keywords": "大模型训练 微调实战案例 系统学习 · 初阶 性能优化 · 中阶 深度优化 · 高阶"
  },
  {
    "id": "minfer",
    "name": "大模型推理",
    "status": "doing",
    "icon": {
      "x": 938.7,
      "y": 485.6
    },
    "disc": {
      "x": 926.7,
      "y": 473.6
    },
    "order": [
      "infer-s2",
      "infer-s3",
      "infer-s4"
    ],
    "keywords": "大模型推理 初阶 · 跑通推理 中阶 · 融合与量化 高阶 · 图模式调优"
  },
  {
    "id": "moperator",
    "name": "Ascend C 算子开发",
    "status": "doing",
    "icon": {
      "x": 884.2,
      "y": 653.4
    },
    "disc": {
      "x": 872.2,
      "y": 641.4
    },
    "order": [
      "operator-s2",
      "operator-s3",
      "operator-s4",
      "operator-s5"
    ],
    "keywords": "Ascend C 算子开发 体验算子 系统学习 算子开发实战 算子性能优化"
  },
  {
    "id": "mapp",
    "name": "离线推理应用",
    "status": "doing",
    "icon": {
      "x": 707.8,
      "y": 653.4
    },
    "disc": {
      "x": 695.8,
      "y": 641.4
    },
    "order": [
      "app-s2",
      "app-s3",
      "app-s4"
    ],
    "keywords": "离线推理应用 环境与模型转换 ACL 推理与调优 持续建设"
  },
  {
    "id": "mrecsys",
    "name": "推荐系统",
    "status": "doing",
    "icon": {
      "x": 653.3,
      "y": 485.6
    },
    "disc": {
      "x": 641.3,
      "y": 473.6
    },
    "order": [
      "recsys-s2",
      "recsys-s3",
      "recsys-s4",
      "recsys-s5"
    ],
    "keywords": "推荐系统 跑通 CTR 进阶建模 工程化 NPU 推理优化"
  }
];

const LEAVES = [
  {
    "id": "train-s2",
    "parent": "mtrain",
    "status": "todo",
    "box": [
      633.8,
      244.2
    ],
    "label": [
      "微调实战案例",
      "半天 · 可选"
    ],
    "curve": "M794.1 381.0C762.1 339.4 718.0 301.5 684.4 274.8",
    "full": "M820.0 556.0C780.6 449.4 718.0 339.7 669.3 260.2"
  },
  {
    "id": "train-s3",
    "parent": "mtrain",
    "status": "done",
    "box": [
      731.0,
      202.2
    ],
    "label": [
      "系统学习",
      "初阶"
    ],
    "curve": "M810.1 371.4C803.9 324.3 786.5 274.6 772.3 238.4",
    "full": "M820.0 556.0C815.3 439.0 788.9 311.6 766.5 218.2"
  },
  {
    "id": "train-s4",
    "parent": "mtrain",
    "status": "done",
    "box": [
      836.4,
      212.1
    ],
    "label": [
      "性能优化",
      "中阶"
    ],
    "curve": "M830.1 371.4C848.5 331.4 859.4 283.7 866.1 248.2",
    "full": "M820.0 556.0C850.8 446.6 864.6 321.0 871.9 228.1"
  },
  {
    "id": "train-s5",
    "parent": "mtrain",
    "status": "todo",
    "box": [
      939.8,
      235.3
    ],
    "label": [
      "深度优化",
      "高阶"
    ],
    "curve": "M845.5 380.6C890.3 347.4 931.4 301.3 960.4 266.1",
    "full": "M820.0 556.0C885.0 458.6 938.5 340.0 975.3 251.3"
  },
  {
    "id": "infer-s2",
    "parent": "minfer",
    "status": "done",
    "box": [
      1053.1,
      344.9
    ],
    "label": [
      "初阶",
      "跑通推理"
    ],
    "curve": "M985.9 482.2C1021.5 450.8 1053.0 408.8 1075.0 376.9",
    "full": "M820.0 556.0C919.1 500.4 1017.7 421.4 1088.6 360.9"
  },
  {
    "id": "infer-s3",
    "parent": "minfer",
    "status": "done",
    "box": [
      1109.8,
      434.3
    ],
    "label": [
      "中阶",
      "融合与量化"
    ],
    "curve": "M996.9 498.5C1042.6 490.8 1090.5 472.0 1125.3 456.8",
    "full": "M820.0 556.0C934.8 533.1 1056.5 487.1 1145.3 450.3"
  },
  {
    "id": "infer-s4",
    "parent": "minfer",
    "status": "todo",
    "box": [
      1116.5,
      540.0
    ],
    "label": [
      "高阶",
      "图模式调优"
    ],
    "curve": "M997.6 518.2C1041.5 536.1 1093.2 545.5 1131.6 551.0",
    "full": "M820.0 556.0C932.9 569.3 1059.0 563.3 1152.0 556.0"
  },
  {
    "id": "operator-s2",
    "parent": "moperator",
    "status": "done",
    "box": [
      1080.3,
      690.7
    ],
    "label": [
      "体验算子",
      "约 2h"
    ],
    "curve": "M943.8 682.4C994.2 697.2 1052.1 702.0 1095.0 703.8",
    "full": "M820.0 556.0C914.5 619.1 1029.7 671.0 1115.8 706.7"
  },
  {
    "id": "operator-s3",
    "parent": "moperator",
    "status": "done",
    "box": [
      1026.3,
      781.8
    ],
    "label": [
      "系统学习",
      "约 12h"
    ],
    "curve": "M936.5 699.6C969.2 734.0 1012.5 764.0 1045.3 784.9",
    "full": "M820.0 556.0C892.5 647.9 988.8 735.4 1061.8 797.8"
  },
  {
    "id": "operator-s4",
    "parent": "moperator",
    "status": "done",
    "box": [
      935.2,
      835.8
    ],
    "label": [
      "算子开发实战",
      "工程化"
    ],
    "curve": "M920.3 711.2C929.0 754.5 948.2 799.4 963.6 832.0",
    "full": "M820.0 556.0C859.4 662.6 922.0 772.3 970.7 851.8"
  },
  {
    "id": "operator-s5",
    "parent": "moperator",
    "status": "done",
    "box": [
      838.0,
      877.8
    ],
    "label": [
      "算子性能优化",
      "进阶"
    ],
    "curve": "M902.5 712.9C885.7 766.1 879.6 827.5 876.8 873.1",
    "full": "M820.0 556.0C824.7 673.0 851.1 800.4 873.5 893.8"
  },
  {
    "id": "app-s2",
    "parent": "mapp",
    "status": "done",
    "box": [
      681.9,
      855.8
    ],
    "label": [
      "环境与模型转换",
      "约 1–2h"
    ],
    "curve": "M729.2 713.3C718.8 759.5 718.0 812.0 719.0 850.8",
    "full": "M820.0 556.0C772.5 659.3 739.2 781.1 717.4 871.8"
  },
  {
    "id": "app-s3",
    "parent": "mapp",
    "status": "done",
    "box": [
      583.5,
      816.7
    ],
    "label": [
      "ACL 推理与调优",
      "约 2–3h"
    ],
    "curve": "M710.7 706.5C678.2 739.6 650.5 782.9 631.3 815.7",
    "full": "M820.0 556.0C740.6 642.0 669.2 750.8 619.0 832.7"
  },
  {
    "id": "app-s4",
    "parent": "mapp",
    "status": "todo",
    "box": [
      515.9,
      735.1
    ],
    "label": [
      "持续建设",
      "扩展中"
    ],
    "curve": "M698.5 691.0C652.5 702.4 605.2 725.1 570.8 743.2",
    "full": "M820.0 556.0C720.9 611.6 622.3 690.6 551.4 751.1"
  },
  {
    "id": "recsys-s2",
    "parent": "mrecsys",
    "status": "done",
    "box": [
      456.6,
      591.9
    ],
    "label": [
      "跑通 CTR",
      "约 2h"
    ],
    "curve": "M645.5 526.5C596.1 544.1 546.4 574.3 510.6 598.1",
    "full": "M820.0 556.0C706.4 560.5 582.8 586.2 492.1 607.9"
  },
  {
    "id": "recsys-s3",
    "parent": "mrecsys",
    "status": "done",
    "box": [
      446.7,
      486.5
    ],
    "label": [
      "进阶建模",
      "约 4h"
    ],
    "curve": "M641.4 508.3C594.6 499.7 542.0 500.9 503.2 503.3",
    "full": "M820.0 556.0C707.3 524.3 578.0 510.0 482.2 502.5"
  },
  {
    "id": "recsys-s4",
    "parent": "mrecsys",
    "status": "done",
    "box": [
      488.7,
      389.3
    ],
    "label": [
      "工程化",
      "约 2h"
    ],
    "curve": "M647.6 489.4C615.1 459.5 573.2 434.4 541.5 417.1",
    "full": "M820.0 556.0C725.5 492.9 610.3 441.0 524.2 405.3"
  },
  {
    "id": "recsys-s5",
    "parent": "mrecsys",
    "status": "done",
    "box": [
      542.7,
      298.2
    ],
    "label": [
      "NPU 推理优化",
      "约 1h"
    ],
    "curve": "M661.1 477.5C643.3 424.7 612.2 371.4 587.7 332.9",
    "full": "M820.0 556.0C747.5 464.1 651.2 376.6 578.2 314.2"
  }
];

const MODULE_ENTRIES = [];

const TABS = [];

const OVERVIEW = {
  "percent": 62,
  "counts": [
    15,
    5,
    4
  ],
  "rec": {
    "tag": "first",
    "title": "从「通识 · CANN 基础」开始",
    "desc": "跑通第一个算子，4 门第一课，约 40 分钟。",
    "target": "mtrain"
  },
  "focus": {
    "title": "通识 · CANN 基础",
    "tag": "first",
    "desc": "5 条技术主线的共同起点：AI 基础 / NPU / CANN / NPU 实践。",
    "checks": [
      "AI 基础",
      "NPU",
      "CANN",
      "NPU 实践"
    ],
    "related": [
      {
        "name": "大模型训练",
        "target": "mtrain"
      },
      {
        "name": "大模型推理",
        "target": "minfer"
      },
      {
        "name": "Ascend C 算子开发",
        "target": "moperator"
      },
      {
        "name": "离线推理应用",
        "target": "mapp"
      },
      {
        "name": "推荐系统",
        "target": "mrecsys"
      }
    ]
  },
  "button": "从第一课开始"
};

const MID_DETAIL = {
  "mtrain": {
    "percent": 50,
    "rec": {
      "tag": "first",
      "title": "推荐先学：微调实战案例",
      "desc": "一个可用领域模型 · 半天 · 可选",
      "target": "train-s2"
    },
    "tag": "steady",
    "desc": "围绕 Qwen3 Wordle 任务，从 SFT、RL 到算子、通信与训练性能优化。",
    "checks": [
      "微调实战案例",
      "系统学习 · 初阶",
      "性能优化 · 中阶",
      "深度优化 · 高阶"
    ],
    "related": [
      {
        "name": "微调实战案例",
        "target": "train-s2"
      },
      {
        "name": "系统学习 · 初阶",
        "target": "train-s3"
      }
    ]
  },
  "minfer": {
    "percent": 67,
    "rec": {
      "tag": "first",
      "title": "推荐先学：初阶 · 跑通推理",
      "desc": "Baseline + 首份 Profiling · 约 3–4h",
      "target": "infer-s2"
    },
    "tag": "steady",
    "desc": "以 Qwen3-8B 为主线，依次跑通推理、融合、量化与图模式调优。",
    "checks": [
      "初阶 · 跑通推理",
      "中阶 · 融合与量化",
      "高阶 · 图模式调优"
    ],
    "related": [
      {
        "name": "初阶 · 跑通推理",
        "target": "infer-s2"
      },
      {
        "name": "中阶 · 融合与量化",
        "target": "infer-s3"
      }
    ]
  },
  "moperator": {
    "percent": 100,
    "rec": {
      "tag": "first",
      "title": "推荐先学：体验算子",
      "desc": "跑通并调用第一个算子 · 约 2h",
      "target": "operator-s2"
    },
    "tag": "first",
    "desc": "深入 AI Core 架构、Vector/Cube 三级流水线、动态 Tiling 切分、融合算子与 msProf 剖析调优。",
    "checks": [
      "体验算子",
      "系统学习",
      "算子开发实战",
      "算子性能优化"
    ],
    "related": [
      {
        "name": "体验算子",
        "target": "operator-s2"
      },
      {
        "name": "系统学习",
        "target": "operator-s3"
      }
    ]
  },
  "mapp": {
    "percent": 67,
    "rec": {
      "tag": "first",
      "title": "推荐先学：环境与模型转换",
      "desc": "可部署的 .om 模型 · 约 1–2h",
      "target": "app-s2"
    },
    "tag": "good",
    "desc": "以 YOLOv13 为例，完成 ONNX 转换、ACL 离线推理和多流调优。",
    "checks": [
      "环境与模型转换",
      "ACL 推理与调优",
      "持续建设"
    ],
    "related": [
      {
        "name": "环境与模型转换",
        "target": "app-s2"
      },
      {
        "name": "ACL 推理与调优",
        "target": "app-s3"
      }
    ]
  },
  "mrecsys": {
    "percent": 100,
    "rec": {
      "tag": "first",
      "title": "推荐先学：跑通 CTR",
      "desc": "首个 CTR 模型 + AUC · 约 2h",
      "target": "recsys-s2"
    },
    "tag": "next",
    "desc": "从 CTR 排序到召回、多任务建模、工程化和 NPU 推理优化。",
    "checks": [
      "跑通 CTR",
      "进阶建模",
      "工程化",
      "NPU 推理优化"
    ],
    "related": [
      {
        "name": "跑通 CTR",
        "target": "recsys-s2"
      },
      {
        "name": "进阶建模",
        "target": "recsys-s3"
      }
    ]
  }
};

const COURSE = {
  "train-s2": {
    "title": "微调实战案例",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "半天 · 可选"
      ],
      [
        "所属主线",
        "大模型训练"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "一个可用领域模型",
        [
          [
            "video",
            "Qwen3-1.7B 全参 SFT"
          ],
          [
            "video",
            "接入 NPU 推理框架"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "系统学习 · 初阶",
        "target": "train-s3"
      },
      {
        "name": "性能优化 · 中阶",
        "target": "train-s4"
      },
      {
        "name": "深度优化 · 高阶",
        "target": "train-s5"
      }
    ]
  },
  "train-s3": {
    "title": "系统学习 · 初阶",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "2–3 周"
      ],
      [
        "所属主线",
        "大模型训练"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "从格式学习到策略学习",
        [
          [
            "doc",
            "Wordle 协议与基线训练"
          ],
          [
            "doc",
            "GRPO 强化学习"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "微调实战案例",
        "target": "train-s2"
      },
      {
        "name": "性能优化 · 中阶",
        "target": "train-s4"
      },
      {
        "name": "深度优化 · 高阶",
        "target": "train-s5"
      }
    ]
  },
  "train-s4": {
    "title": "性能优化 · 中阶",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "2–3 周"
      ],
      [
        "所属主线",
        "大模型训练"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "精度不变，训练效率提升",
        [
          [
            "doc",
            "Attention 算子"
          ],
          [
            "doc",
            "变长与并行"
          ],
          [
            "doc",
            "TorchTitan-NPU FSDP2"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "微调实战案例",
        "target": "train-s2"
      },
      {
        "name": "系统学习 · 初阶",
        "target": "train-s3"
      },
      {
        "name": "深度优化 · 高阶",
        "target": "train-s5"
      }
    ]
  },
  "train-s5": {
    "title": "深度优化 · 高阶",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "建设中"
      ],
      [
        "所属主线",
        "大模型训练"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "显存下降，吞吐提升",
        [
          [
            "video",
            "图与融合"
          ],
          [
            "video",
            "显存优化"
          ],
          [
            "video",
            "并行策略"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "微调实战案例",
        "target": "train-s2"
      },
      {
        "name": "系统学习 · 初阶",
        "target": "train-s3"
      },
      {
        "name": "性能优化 · 中阶",
        "target": "train-s4"
      }
    ]
  },
  "infer-s2": {
    "title": "初阶 · 跑通推理",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 3–4h"
      ],
      [
        "所属主线",
        "大模型推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "Baseline + 首份 Profiling",
        [
          [
            "doc",
            "BF16 推理"
          ],
          [
            "doc",
            "Profiling 分析"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "中阶 · 融合与量化",
        "target": "infer-s3"
      },
      {
        "name": "高阶 · 图模式调优",
        "target": "infer-s4"
      }
    ]
  },
  "infer-s3": {
    "title": "中阶 · 融合与量化",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "约 4–6h"
      ],
      [
        "所属主线",
        "大模型推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "精度对齐，推理提速",
        [
          [
            "doc",
            "Dense RMSNorm 融合"
          ],
          [
            "video",
            "W8A8 量化"
          ],
          [
            "video",
            "自定义量化算子"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "初阶 · 跑通推理",
        "target": "infer-s2"
      },
      {
        "name": "高阶 · 图模式调优",
        "target": "infer-s4"
      }
    ]
  },
  "infer-s4": {
    "title": "高阶 · 图模式调优",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "可选"
      ],
      [
        "所属主线",
        "大模型推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "形成图后端选择建议",
        [
          [
            "video",
            "GE Graph / NPU Graph EX"
          ],
          [
            "doc",
            "o_proj 权重预取"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "初阶 · 跑通推理",
        "target": "infer-s2"
      },
      {
        "name": "中阶 · 融合与量化",
        "target": "infer-s3"
      }
    ]
  },
  "operator-s2": {
    "title": "体验算子",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 2h"
      ],
      [
        "所属主线",
        "算子开发"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "跑通并调用第一个算子",
        [
          [
            "video",
            "10 分钟体验自定义算子"
          ],
          [
            "video",
            "10 分钟体验算子 API"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "系统学习",
        "target": "operator-s3"
      },
      {
        "name": "算子开发实战",
        "target": "operator-s4"
      },
      {
        "name": "算子性能优化",
        "target": "operator-s5"
      }
    ]
  },
  "operator-s3": {
    "title": "系统学习",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 12h"
      ],
      [
        "所属主线",
        "算子开发"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "能独立编写 Ascend C 算子",
        [
          [
            "doc",
            "Ascend C（Kernel 直调版）"
          ],
          [
            "doc",
            "融合算子与调试"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "体验算子",
        "target": "operator-s2"
      },
      {
        "name": "算子开发实战",
        "target": "operator-s4"
      },
      {
        "name": "算子性能优化",
        "target": "operator-s5"
      }
    ]
  },
  "operator-s4": {
    "title": "算子开发实战",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "工程化"
      ],
      [
        "所属主线",
        "算子开发"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "自定义算子开发与集成",
        [
          [
            "video",
            "工程版系列"
          ],
          [
            "video",
            "Vector / Conv 算子"
          ],
          [
            "video",
            "MC2 融合算子"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "体验算子",
        "target": "operator-s2"
      },
      {
        "name": "系统学习",
        "target": "operator-s3"
      },
      {
        "name": "算子性能优化",
        "target": "operator-s5"
      }
    ]
  },
  "operator-s5": {
    "title": "算子性能优化",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "进阶"
      ],
      [
        "所属主线",
        "算子开发"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "算子级性能调优",
        [
          [
            "video",
            "Vector / Cube 类"
          ],
          [
            "video",
            "CV 融合 / 通算融合"
          ],
          [
            "video",
            "SIMD / SIMT / Scalar"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "体验算子",
        "target": "operator-s2"
      },
      {
        "name": "系统学习",
        "target": "operator-s3"
      },
      {
        "name": "算子开发实战",
        "target": "operator-s4"
      }
    ]
  },
  "app-s2": {
    "title": "环境与模型转换",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 1–2h"
      ],
      [
        "所属主线",
        "离线推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "可部署的 .om 模型",
        [
          [
            "doc",
            "准备 YOLOv13"
          ],
          [
            "doc",
            "导出 ONNX · ATC 编译"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "ACL 推理与调优",
        "target": "app-s3"
      },
      {
        "name": "持续建设",
        "target": "app-s4"
      }
    ]
  },
  "app-s3": {
    "title": "ACL 推理与调优",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "约 2–3h"
      ],
      [
        "所属主线",
        "离线推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "端到端推理 + 性能基线",
        [
          [
            "doc",
            "ACL C++ 推理"
          ],
          [
            "doc",
            "后处理与可视化"
          ],
          [
            "doc",
            "多流参数调优"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "环境与模型转换",
        "target": "app-s2"
      },
      {
        "name": "持续建设",
        "target": "app-s4"
      }
    ]
  },
  "app-s4": {
    "title": "持续建设",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "扩展中"
      ],
      [
        "所属主线",
        "离线推理"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "更多应用开发课程",
        [
          [
            "video",
            "GE / ATC / 模型转换全流程"
          ],
          [
            "video",
            "应用开发课程"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "环境与模型转换",
        "target": "app-s2"
      },
      {
        "name": "ACL 推理与调优",
        "target": "app-s3"
      }
    ]
  },
  "recsys-s2": {
    "title": "跑通 CTR",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 2h"
      ],
      [
        "所属主线",
        "推荐系统"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "首个 CTR 模型 + AUC",
        [
          [
            "doc",
            "QuickStart：CTR 预测"
          ],
          [
            "doc",
            "CTRTrainer → AUC"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "进阶建模",
        "target": "recsys-s3"
      },
      {
        "name": "工程化",
        "target": "recsys-s4"
      },
      {
        "name": "NPU 推理优化",
        "target": "recsys-s5"
      }
    ]
  },
  "recsys-s3": {
    "title": "进阶建模",
    "meta": [
      [
        "课程数",
        "3",
        "门"
      ],
      [
        "预计时长",
        "约 4h"
      ],
      [
        "所属主线",
        "推荐系统"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      3
    ],
    "chapters": [
      [
        "阶段目标",
        "排序 + 召回 + 多任务模型",
        [
          [
            "doc",
            "DIN 序列兴趣"
          ],
          [
            "doc",
            "DSSM + Annoy"
          ],
          [
            "doc",
            "MMOE 多任务"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "跑通 CTR",
        "target": "recsys-s2"
      },
      {
        "name": "工程化",
        "target": "recsys-s4"
      },
      {
        "name": "NPU 推理优化",
        "target": "recsys-s5"
      }
    ]
  },
  "recsys-s4": {
    "title": "工程化",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 2h"
      ],
      [
        "所属主线",
        "推荐系统"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "可交付模型与实验记录",
        [
          [
            "doc",
            "实验追踪"
          ],
          [
            "video",
            "模型导出与验证"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "跑通 CTR",
        "target": "recsys-s2"
      },
      {
        "name": "进阶建模",
        "target": "recsys-s3"
      },
      {
        "name": "NPU 推理优化",
        "target": "recsys-s5"
      }
    ]
  },
  "recsys-s5": {
    "title": "NPU 推理优化",
    "meta": [
      [
        "课程数",
        "2",
        "门"
      ],
      [
        "预计时长",
        "约 1h"
      ],
      [
        "所属主线",
        "推荐系统"
      ]
    ],
    "progress": 0,
    "lessons": [
      0,
      2
    ],
    "chapters": [
      [
        "阶段目标",
        "latency 与吞吐基线",
        [
          [
            "video",
            "DIN 多进程控核推理"
          ],
          [
            "video",
            "TorchAir 整图控核"
          ]
        ]
      ]
    ],
    "related": [
      {
        "name": "跑通 CTR",
        "target": "recsys-s2"
      },
      {
        "name": "进阶建模",
        "target": "recsys-s3"
      },
      {
        "name": "工程化",
        "target": "recsys-s4"
      }
    ]
  }
};
