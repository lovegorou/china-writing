import re
import argparse
import pandas as pd
import sys
import csv
import os
import math
import xml.etree.ElementTree as ET
from xml.dom import minidom

# ====================== 原有功能 ======================
def txt_to_paragraph_csv(txt_path, output_csv, min_len=50, merge_lines=False):
    with open(txt_path, 'r', encoding='utf-8') as f:
        text = f.read()
    if merge_lines:
        lines = text.splitlines(keepends=True)
        merged = []
        for line in lines:
            if line.strip() == '':
                merged.append('\n')
            else:
                merged.append(line.rstrip('\n') + ' ')
        text = ''.join(merged)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    raw_paras = re.split(r'\n\s*\n', text)
    paras = []
    for p in raw_paras:
        clean = p.strip()
        if len(clean) >= min_len:
            paras.append(clean)
    df = pd.DataFrame({'paragraph_id': range(1, len(paras) + 1), 'text': paras})
    df.to_csv(output_csv, index=False, encoding='utf-8', quoting=csv.QUOTE_ALL)
    print(f"✅ 已生成段落CSV: {output_csv} (共 {len(paras)} 段)")

def create_empty_template(output_excel, work_id='POUND_01', work_title='Cathay', author='Ezra Pound'):
    columns = ['work_id','work_title','author','paragraph_id','text','has_chinese_writing',
               'element_type','element_subtype','imagination_type','source_text','misreading_score','notes']
    df = pd.DataFrame(columns=columns)
    df.to_excel(output_excel, index=False)
    print(f"✅ 已生成空标注模板: {output_excel}")

def export_train_csv(excel_path, output_csv='train.csv'):
    df = pd.read_excel(excel_path)
    raw = df['has_chinese_writing'].astype(str).str.strip()
    label_map = {'是':1,'yes':1,'Yes':1,'YES':1,'否':0,'no':0,'No':0,'NO':0}
    df['label'] = raw.map(label_map).fillna(0).astype(int)
    train_df = df[['text','label']]
    train_df.to_csv(output_csv, index=False, encoding='utf-8', quoting=csv.QUOTE_ALL)
    pos = train_df['label'].sum()
    print(f"✅ 训练数据已导出: {output_csv} (总数 {len(train_df)}, 正样本 {pos})")

def export_tei_xml(excel_path, output_xml='corpus.xml', corpus_title='语料库'):
    df = pd.read_excel(excel_path)
    root = ET.Element('TEI', xmlns="http://www.tei-c.org/ns/1.0")
    header = ET.SubElement(root, 'teiHeader')
    file_desc = ET.SubElement(header, 'fileDesc')
    title_stmt = ET.SubElement(file_desc, 'titleStmt')
    title = ET.SubElement(title_stmt, 'title')
    title.text = corpus_title
    text_elem = ET.SubElement(root, 'text')
    body = ET.SubElement(text_elem, 'body')
    for _, row in df.iterrows():
        work_id = str(row.get('work_id','UNKNOWN'))
        para_id = str(row.get('paragraph_id',''))
        xml_id = f"{work_id}_{para_id}"
        p = ET.SubElement(body, 'p', {'{http://www.w3.org/XML/1998/namespace}id': xml_id})
        para_text = str(row['text']) if pd.notna(row['text']) else ''
        has_chinese = str(row.get('has_chinese_writing','')).strip()
        if has_chinese in ['是','yes','Yes','YES']:
            seg_attrib = {'type':'chinese_writing'}
            for col, attr in [('element_type','subType'),('element_subtype','subTypeDetail'),
                              ('imagination_type','imaginationType'),('source_text','source'),
                              ('misreading_score','misreading')]:
                val = row.get(col)
                if pd.notna(val) and str(val).strip()!='':
                    seg_attrib[attr] = str(val).strip()
            seg = ET.SubElement(p, 'seg', seg_attrib)
            seg.text = para_text
        else:
            p.text = para_text
    xml_str = ET.tostring(root, encoding='utf-8')
    dom = minidom.parseString(xml_str)
    pretty_xml = dom.toprettyxml(indent="  ", encoding='utf-8')
    with open(output_xml, 'wb') as f:
        f.write(pretty_xml)
    print(f"✅ TEI XML 已生成: {output_xml}")

# ====================== 新增功能：stats ======================
def annotation_stats(excel_path):
    """阅读标注Excel，输出进度和错误统计"""
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"❌ 无法读取文件: {e}")
        return

    total = len(df)
    if total == 0:
        print("📭 空表格，无数据")
        return

    # 统计 has_chinese_writing 列
    if 'has_chinese_writing' not in df.columns:
        print("❌ 缺少 'has_chinese_writing' 列")
        return

    raw = df['has_chinese_writing'].astype(str).str.strip()
    annotated = raw[raw != '']
    empty_hcw = raw[raw == '']

    # 只统计已标注的
    pos = annotated.isin(['是', 'yes', 'Yes', 'YES']).sum()
    neg = annotated.isin(['否', 'no', 'No', 'NO']).sum()
    unk = annotated[~annotated.isin(['是','yes','Yes','YES','否','no','No','NO'])]

    print(f"\n========== 标注进度报告 ==========")
    print(f"总段落: {total}")
    print(f"已标注(has_chinese_writing): {len(annotated)} ({len(annotated)/total*100:.1f}%)")
    print(f"  正样本(是): {pos} 条")
    print(f"  负样本(否): {neg} 条")
    if len(unk) > 0:
        print(f"  ⚠️ 非法值: {len(unk)} 条 → 值: {unk.unique()}")
    if len(empty_hcw) > 0:
        print(f"  ⚠️ 空值: {len(empty_hcw)} 条")

    # 检查 imagination_type 是否为空（只针对 has_chinese_writing 为“是”的行）
    pos_mask = raw.isin(['是', 'yes', 'Yes', 'YES'])
    if pos_mask.sum() > 0:
        pos_df = df[pos_mask]
        if 'imagination_type' in df.columns:
            empty_imag = pos_df['imagination_type'].isna() | (pos_df['imagination_type'].astype(str).str.strip() == '')
            if empty_imag.sum() > 0:
                print(f"  ⚠️ imagination_type 为空: {empty_imag.sum()} 行 (正样本段落)")
        else:
            print("  ℹ️ 无 'imagination_type' 列")
    print("==================================\n")

# ====================== 新增功能：validate ======================
def validate_annotations(excel_path):
    """检查标注格式错误，并输出详细错误列表"""
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"❌ 无法读取文件: {e}")
        return

    errors = []
    # 检查列是否存在
    required_cols = ['has_chinese_writing', 'element_type', 'element_subtype', 'imagination_type', 'source_text', 'misreading_score']
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠️ 注意: 缺少列 '{col}'，将跳过相关检查")
            df[col] = ''

    for idx, row in df.iterrows():
        row_num = idx + 2  # Excel 行号 (1-indexed + 表头)
        hcw = str(row['has_chinese_writing']).strip() if pd.notna(row['has_chinese_writing']) else ''
        ele_type = str(row['element_type']) if pd.notna(row['element_type']) else ''
        ele_subtype = str(row['element_subtype']) if pd.notna(row['element_subtype']) else ''
        imag_type = str(row['imagination_type']) if pd.notna(row['imagination_type']) else ''
        source = str(row['source_text']) if pd.notna(row['source_text']) else ''
        miss = row['misreading_score']

        # 1. has_chinese_writing 必须填写
        if hcw == '':
            errors.append(f"第{row_num}行: has_chinese_writing 为空")
        elif hcw not in ['是','否','yes','Yes','YES','no','No','NO']:
            errors.append(f"第{row_num}行: has_chinese_writing 非法值 '{hcw}'")

        # 2. 多值字段检查中文分号
        for col_name, col_val in [('element_type', ele_type), ('element_subtype', ele_subtype), ('imagination_type', imag_type)]:
            if '；' in col_val:
                errors.append(f"第{row_num}行: {col_name} 使用了中文分号 '；' → 应改为英文 ';'")
            if '，' in col_val:
                errors.append(f"第{row_num}行: {col_name} 使用了中文逗号 '，'，如果是分隔请改为英文分号 ';'")

        # 3. misreading_score 应为空或数字
        if pd.notna(miss):
            try:
                val = float(miss)
                if val < 1 or val > 5:
                    errors.append(f"第{row_num}行: misreading_score 超出范围 '{miss}' (应为1-5)")
            except ValueError:
                errors.append(f"第{row_num}行: misreading_score 不是数字 '{miss}'")

        # 4. 正样本段落 imagination_type 不应为空（这里只做提醒，不强制报错）
        if hcw in ['是','yes','Yes','YES'] and imag_type.strip() == '':
            errors.append(f"第{row_num}行: 正样本段落 imagination_type 为空 (建议填写)")

    if errors:
        print(f"\n========== 格式检查结果：发现 {len(errors)} 个问题 ==========")
        for err in errors:
            print(f"  ❌ {err}")
        print("===============================================\n")
    else:
        print("✅ 所有格式检查通过，未发现问题。")

# ====================== 新增功能：split ======================
def split_annotation(excel_path, workers=3, output_dir='tasks'):
    """将标注模板按行数平均分配给多个标注者"""
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"❌ 无法读取文件: {e}")
        return

    total = len(df)
    if total == 0:
        print("📭 空表格，无需拆分")
        return

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 计算每个工人的任务量
    chunk_size = math.ceil(total / workers)
    print(f"总段落数: {total}，分配给 {workers} 位标注者，每人约 {chunk_size} 段")

    for i in range(workers):
        start = i * chunk_size
        end = min(start + chunk_size, total)
        if start >= total:
            break
        sub_df = df.iloc[start:end].copy()
        filename = os.path.join(output_dir, f"task_worker{i+1}.xlsx")
        sub_df.to_excel(filename, index=False)
        print(f"  Worker {i+1}: 行 {start+1} ~ {end} → {filename}")

    print(f"✅ 分配完成，文件保存在 '{output_dir}/' 目录")

# ====================== 主程序 ======================
def main():
    parser = argparse.ArgumentParser(description='中国书写标注工具链')
    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # 子命令1: txt转段落CSV
    parser_csv = subparsers.add_parser('txt2csv', help='将TXT切分为带ID的段落CSV')
    parser_csv.add_argument('txt_file')
    parser_csv.add_argument('--output', default='paras.csv')
    parser_csv.add_argument('--min-len', type=int, default=50)
    parser_csv.add_argument('--merge-lines', action='store_true')

    # 子命令2: 生成空模板
    parser_tpl = subparsers.add_parser('template', help='生成空标注Excel模板')
    parser_tpl.add_argument('--output', default='annotation_template.xlsx')
    parser_tpl.add_argument('--work-id', default='POUND_01')
    parser_tpl.add_argument('--work-title', default='Cathay')
    parser_tpl.add_argument('--author', default='Ezra Pound')

    # 子命令3: 导出训练CSV
    parser_train = subparsers.add_parser('train', help='从标注Excel导出训练CSV')
    parser_train.add_argument('excel_file')
    parser_train.add_argument('--output', default='train.csv')

    # 子命令4: 导出TEI XML
    parser_tei = subparsers.add_parser('tei', help='从标注Excel导出TEI XML')
    parser_tei.add_argument('excel_file')
    parser_tei.add_argument('--output', default='corpus.xml')
    parser_tei.add_argument('--title', default='语料库')

    # 子命令5: stats 标注进度
    parser_stats = subparsers.add_parser('stats', help='查看标注进度')
    parser_stats.add_argument('excel_file')

    # 子命令6: validate 格式校验
    parser_val = subparsers.add_parser('validate', help='检查标注格式错误')
    parser_val.add_argument('excel_file')

    # 子命令7: split 任务分配
    parser_split = subparsers.add_parser('split', help='分配标注任务给多个成员')
    parser_split.add_argument('excel_file')
    parser_split.add_argument('--workers', type=int, default=3, help='标注人数')
    parser_split.add_argument('--output-dir', default='tasks', help='输出目录')

    args = parser.parse_args()

    if args.command == 'txt2csv':
        txt_to_paragraph_csv(args.txt_file, args.output, args.min_len, args.merge_lines)
    elif args.command == 'template':
        create_empty_template(args.output, args.work_id, args.work_title, args.author)
    elif args.command == 'train':
        export_train_csv(args.excel_file, args.output)
    elif args.command == 'tei':
        export_tei_xml(args.excel_file, args.output, args.title)
    elif args.command == 'stats':
        annotation_stats(args.excel_file)
    elif args.command == 'validate':
        validate_annotations(args.excel_file)
    elif args.command == 'split':
        split_annotation(args.excel_file, args.workers, args.output_dir)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()