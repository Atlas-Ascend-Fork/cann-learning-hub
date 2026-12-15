#!/bin/bash
# ============================================================
# Qwen1.5-0.5B-Chat ONNX -> OM 模型转换脚本 (昇腾香橙派 310B)
# ============================================================
# 使用说明：
#   1. 确保已安装 CANN 9.0 完整工具包 (非仅runtime)
#   2. 确保已设置环境变量: source ~/.bashrc (含CANN环境)
#   3. 在项目根目录执行: bash convert_atc.sh
# ============================================================

# 设置CANN环境变量 (根据实际安装路径调整)
# source /usr/local/Ascend/ascend-toolkit/set_env.sh

echo "============================================"
echo "  ATC模型转换: ONNX -> OM (Ascend310B)"
echo "============================================"

# 创建输出目录
mkdir -p ./om_export

# 查看ONNX模型信息
echo "[1/2] ONNX模型信息:"
echo "  路径: ./onnx_export/qwen_merged.onnx"
if [ ! -f "./onnx_export/qwen_merged.onnx" ]; then
    echo "错误: 未找到 ./onnx_export/qwen_merged.onnx, 请先完成模型导出"
    exit 1
fi
ls -lh ./onnx_export/qwen_merged.onnx

# ============================================================
# 关键修正说明:
#   原命令使用 --soc_version=Ascend910B3 (错误!)
#   香橙派使用的是 Ascend 310B 芯片
#   应改为 --soc_version=Ascend310B4
#
#   仓库导出的 ONNX 模型包含 3 个输入:
#   input_ids / attention_mask / position_ids,
#   --input_shape 需完整声明三者, 否则转换失败
# ============================================================

# 执行ATC转换
echo ""
echo "[2/2] 开始ATC转换..."
if ! atc --framework=5 \
    --model='./onnx_export/qwen_merged.onnx' \
    --output='./om_export/qwen_merged' \
    --soc_version=Ascend310B4 \
    --input_shape='input_ids:1,32;attention_mask:1,32;position_ids:1,32' \
    --log=error; then
    echo ""
    echo "============================================"
    echo "  ATC 转换命令执行失败，请检查错误信息"
    echo "============================================"
    exit 1
fi

# 检查转换结果
if [ -f "./om_export/qwen_merged.om" ]; then
    echo ""
    echo "============================================"
    echo "  转换成功!"
    echo "============================================"
    ls -lh ./om_export/qwen_merged.om
    echo ""
    echo "现在可以运行: python3 qwen1.5-0.5b-chat.py"
else
    echo ""
    echo "============================================"
    echo "  转换失败，请检查错误信息"
    echo "============================================"
    echo "常见问题:"
    echo "  1. soc_version不匹配 -> 确认芯片型号(Ascend310B3或Ascend310B4)"
    echo "  2. input_shape与ONNX输入节点不一致 -> 检查模型输入数(是否含position_ids)"
    echo "  3. 内存不足 -> 增大swap或减小seq_len"
    echo "  4. CANN环境未设置 -> source set_env.sh"
    exit 1
fi
