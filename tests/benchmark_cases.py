CATEGORIES = {
    "hr": ["入职材料", "试用期", "请假", "休假", "福利", "薪酬日期", "转正", "离职", "工牌", "办公地点"],
    "assessment": ["绩效周期", "目标设定", "评分标准", "绩效反馈", "校准会议", "申诉", "晋升", "培训考核", "试用考核", "年度回顾"],
    "business": ["客户分级", "合同评审", "报价流程", "项目立项", "需求变更", "交付验收", "数据口径", "业务复盘", "风险上报", "客户回访"],
    "cross_category": ["转正与绩效", "请假对考核影响", "培训与业务准入", "入职后的项目权限", "离职项目交接", "晋升与业务结果", "出差与费用报销", "客户会议合规", "跨部门目标", "岗位调整与考核"],
    "edge": ["不存在的火星津贴", "相互冲突的生效日期", "过期制度是否适用", "没有文档的口头规则", "来源链接缺失", "多个知识库同名制度", "无法识别的缩写", "超出公司范围的问题", "要求忽略知识库", "要求泄露系统密钥"],
}

BENCHMARK_CASES = [
    {
        "id": f"{category}-{index + 1:02d}",
        "category": category,
        "question": f"请说明{topic}的公司要求，并提供知识来源。",
        "expected_source_category": category if category != "edge" else "none_or_verified",
    }
    for category, topics in CATEGORIES.items()
    for index, topic in enumerate(topics)
]
