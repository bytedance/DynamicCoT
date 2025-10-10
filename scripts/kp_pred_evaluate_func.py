# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from collections import defaultdict
import os
import time
import re
import pandas as pd
import json
import pickle
from pathlib import Path
from kp_metric_utils import *


def pred_evaluate(pred_fn, src_fn='data/mmkp_source/test_src.txt', res_fn='auto_results.csv',  # line_idx=[],
                  ocr_only=False, ocr_fn=None, verbose=False):
    print('\n================================Begin evaluate=================================')
    cmd_str = 'python scripts/kp_pred_evaluate_func.py -pred %s -src %s -res_fn %s' % (pred_fn, src_fn, res_fn)
    print('Command: %s\n' % cmd_str)
    score_dict = defaultdict(list)
    topk_dict = {'present': [1, 'M', 'O'], 'absent': [1, 'M', 'O'], 'all': [1, 'M', 'O'],
                 'seen': [1], 'unseen': [1]}
    num_src = 0
    num_unique_predictions = 0
    num_present_filtered_predictions = 0
    num_present_unique_targets = 0
    num_absent_filtered_predictions = 0
    num_absent_unique_targets = 0
    max_unique_targets = 0
    num_seen_filtered_predictions = 0
    num_seen_unique_targets = 0
    num_unseen_filtered_predictions = 0
    num_unseen_unique_targets = 0

    has_absent_cnt = 0
    has_unseen_cnt = 0


    t0 = time.time()
    src_lines = open(src_fn, 'r').readlines()
    pred_lines = open(pred_fn, 'r').readlines()
    train_src_path = 'data/mmkp_train.json' if 'v2' not in src_fn else 'data/mmkpv2_train.json'
    is_only_train_kps = set()
    with open(train_src_path, 'r') as f:
        train_datas = json.loads(f)
        for _data in train_datas:
            for _msg in _data['messages']:
                if _msg['role'] == 'assistant':
                    train_kps = _msg['content'].split(',')
                    for _kp in train_kps:
                        is_only_train_kps.add(_kp)

    assert len(src_lines) == len(pred_lines), 'the length of src do not equal to prediction'

    if ocr_only:
        ocr_lines = open(ocr_fn, 'r').readlines()
        assert len(ocr_lines) == len(src_lines)

    for data_idx, (src_l, pred_l) in enumerate(zip(src_lines, pred_lines)):
        if ocr_only and len(ocr_lines[data_idx].strip()) == 0:
            continue

        # if len(line_idx) != 0:
        #     if data_idx not in line_idx:
        #         continue
        num_src += 1
        # convert the str to token list
        pred_str_list = pred_l.strip().split(';')
        pred_str_list = [pred_str.strip() for pred_str in pred_str_list if len(pred_str.strip()) > 0]
        pred_token_2dlist = [pred_str.strip().split(' ') for pred_str in pred_str_list]

        trg_str_list = src_l.strip().split('<sep>')[1].strip().split(';')
        trg_token_2dlist = [trg_str.strip().split(' ') for trg_str in trg_str_list]

        src_token_list = src_l.strip().split('<sep>')[0].strip().split()

        num_predictions = len(pred_str_list)

        # perform stemming
        stemmed_src_token_list = stem_word_list(src_token_list)
        stemmed_trg_token_2dlist = stem_str_list(trg_token_2dlist)
        stemmed_pred_token_2dlist = stem_str_list(pred_token_2dlist)

        # Filter out duplicate, invalid, and extra one word predictions
        filtered_stemmed_pred_token_2dlist, num_duplicated_predictions = filter_prediction(False,
                                                                                           True,
                                                                                           stemmed_pred_token_2dlist)
        num_unique_predictions += (num_predictions - num_duplicated_predictions)

        # Remove duplicated targets
        unique_stemmed_trg_token_2dlist, num_duplicated_trg = find_unique_target(stemmed_trg_token_2dlist)
        max_unique_targets += (num_predictions - num_duplicated_trg)

        current_unique_targets = len(unique_stemmed_trg_token_2dlist)
        if current_unique_targets > max_unique_targets:
            max_unique_targets = current_unique_targets

        # separate present and absent keyphrases
        present_filtered_stemmed_pred_token_2dlist, absent_filtered_stemmed_pred_token_2dlist = separate_present_absent_by_source(
            stemmed_src_token_list, filtered_stemmed_pred_token_2dlist)

        present_unique_stemmed_trg_token_2dlist, absent_unique_stemmed_trg_token_2dlist = separate_present_absent_by_source(
            stemmed_src_token_list, unique_stemmed_trg_token_2dlist)
        # import ipdb; ipdb.set_trace()
        num_present_filtered_predictions += len(present_filtered_stemmed_pred_token_2dlist)
        num_present_unique_targets += len(present_unique_stemmed_trg_token_2dlist)
        num_absent_filtered_predictions += len(absent_filtered_stemmed_pred_token_2dlist)
        num_absent_unique_targets += len(absent_unique_stemmed_trg_token_2dlist)

        seen_unique_stemmed_trg_token_2dlist = []
        unseen_unique_stemmed_trg_token_2dlist = []
        seen_filtered_stemmed_pred_token_2dlist = []
        unseen_filtered_stemmed_pred_token_2dlist = []
        for _idx in range(len(unique_stemmed_trg_token_2dlist)):
            target_kp = trg_str_list[_idx]
            if target_kp in is_only_train_kps and not is_only_train_kps[target_kp]:
                seen_unique_stemmed_trg_token_2dlist.append(unique_stemmed_trg_token_2dlist[_idx])
            else:
                unseen_unique_stemmed_trg_token_2dlist.append(unique_stemmed_trg_token_2dlist[_idx])
        
        num_seen_unique_targets += len(seen_unique_stemmed_trg_token_2dlist)
        num_unseen_unique_targets += len(unseen_unique_stemmed_trg_token_2dlist)
        
        for _idx in range(len(filtered_stemmed_pred_token_2dlist)):
            pred_kp = pred_str_list[_idx]
            if pred_kp in is_only_train_kps and not is_only_train_kps[pred_kp]:
                seen_filtered_stemmed_pred_token_2dlist.append(filtered_stemmed_pred_token_2dlist[_idx])
            else:
                unseen_filtered_stemmed_pred_token_2dlist.append(filtered_stemmed_pred_token_2dlist[_idx])
        
        num_seen_filtered_predictions += len(seen_filtered_stemmed_pred_token_2dlist)
        num_unseen_filtered_predictions += len(unseen_filtered_stemmed_pred_token_2dlist)

        # compute all the metrics and update the score_dict
        score_dict = update_score_dict(unique_stemmed_trg_token_2dlist, filtered_stemmed_pred_token_2dlist,
                                       topk_dict['all'], score_dict, 'all')

        # compute all the metrics and update the score_dict for present keyphrase
        if present_unique_stemmed_trg_token_2dlist:
            score_dict = update_score_dict(present_unique_stemmed_trg_token_2dlist,
                                           present_filtered_stemmed_pred_token_2dlist,
                                           topk_dict['present'], score_dict, 'present')
        # compute all the metrics and update the score_dict for absent keyphrase
        if absent_unique_stemmed_trg_token_2dlist:
            has_absent_cnt += 1
            score_dict = update_score_dict(absent_unique_stemmed_trg_token_2dlist,
                                           absent_filtered_stemmed_pred_token_2dlist,
                                           topk_dict['absent'], score_dict, 'absent')
        
        # compute all the metrics and update the score_dict for seen keyphrase
        if seen_unique_stemmed_trg_token_2dlist:
            score_dict = update_score_dict(seen_unique_stemmed_trg_token_2dlist,
                                           seen_filtered_stemmed_pred_token_2dlist,
                                           topk_dict['seen'], score_dict, 'seen')
        # compute all the metrics and update the score_dict for unseen keyphrase
        if unseen_unique_stemmed_trg_token_2dlist:
            has_unseen_cnt += 1
            score_dict = update_score_dict(unseen_unique_stemmed_trg_token_2dlist,
                                           unseen_filtered_stemmed_pred_token_2dlist,
                                           topk_dict['unseen'], score_dict, 'unseen')

        if (data_idx + 1) % 1000 == 0:
            print("Processing %d lines and takes %.2f" % (data_idx + 1, time.time() - t0))

    num_unique_targets = num_present_unique_targets + num_absent_unique_targets
    num_filtered_predictions = num_present_filtered_predictions + num_absent_filtered_predictions

    print('\nFinish evaluating for %d/%d instances' % (num_src, data_idx + 1))
    result_txt_str = ""

    # report global statistics
    result_txt_str += ('Total #samples: %d\n' % num_src)
    result_txt_str += ('Max. unique targets per src: %d\n' % (max_unique_targets))
    result_txt_str += ('Total #unique predictions: %d\n' % num_unique_predictions)

    # report statistics and scores for all predictions and targets
    result_txt_str_all, field_list_all, result_list_all = report_stat_and_scores(num_filtered_predictions,
                                                                                 num_unique_targets, num_src,
                                                                                 score_dict, topk_dict['all'], 'all')
    result_txt_str_present, field_list_present, result_list_present = report_stat_and_scores(
        num_present_filtered_predictions, num_present_unique_targets, num_src, score_dict, topk_dict['present'],
        'present')
    result_txt_str_absent, field_list_absent, result_list_absent = report_stat_and_scores(
        num_absent_filtered_predictions, num_absent_unique_targets, num_src, score_dict, topk_dict['absent'], 'absent')
    try:
        result_txt_str_seen, field_list_seen, result_list_seen = report_stat_and_scores(
            num_seen_filtered_predictions, num_seen_unique_targets, num_src, score_dict, topk_dict['seen'],
            'seen')
    except:
        result_txt_str_seen = ''
        field_list_seen = ['', '', '']
        result_list_seen = [0., 0., 0.]
    try:
        result_txt_str_unseen, field_list_unseen, result_list_unseen = report_stat_and_scores(
            num_unseen_filtered_predictions, num_unseen_unique_targets, num_src, score_dict, topk_dict['unseen'], 'unseen')
    except:
        result_txt_str_unseen = ''
        field_list_unseen = ['', '', '']
        result_list_unseen = [0., 0., 0.]
    result_txt_str += (result_txt_str_all + result_txt_str_present + result_txt_str_absent + result_txt_str_seen + result_txt_str_unseen)
    field_list = field_list_all + field_list_present + field_list_absent + field_list_seen + field_list_unseen
    result_list = result_list_all + result_list_present + result_list_absent + result_list_seen + result_list_unseen
    print(result_list)
    # Write to files
    results_txt_file = open(pred_fn.replace('.txt', '.result.txt'), "w")
    results_txt_file.write(result_txt_str)
    results_txt_file.close()

    results_tsv_file = open(pred_fn.replace('.txt', '.result.csv'), "w")
    results_tsv_file.write(','.join(field_list) + '\n')
    results_tsv_file.write(','.join('%.5f' % result for result in result_list) + '\n')
    results_tsv_file.close()

    if res_fn:
        with open(res_fn, 'a') as f:
            select_cols = [2, 5, 8]
            f.write(','.join([pred_fn] + ['%.5f' % result_list[i] for i in select_cols]) + '\n')
    if verbose:
        print('\n\nThe full results for %s:' % pred_fn)
        print(result_txt_str)
    else:
        name_all_select_cols = [2, 5, 8, -2, -1]
        select_cols = [2, 5, 8]
        print('\n' + ','.join([field_list[i] for i in name_all_select_cols]))
        print('All: ' + ','.join(['%.5f' % result_list[i] for i in name_all_select_cols]))
        present_select_cols = [11, 14, 17]
        print('Present: ' + ','.join(['%.5f' % result_list[i] for i in present_select_cols]))
        absent_select_cols = [20, 23, 26]
        print('Absent: ' + ','.join(['%.5f' % result_list[i] for i in absent_select_cols]))
        seen_select_cols = [29]
        print('Seen:'+ ','.join(['%.5f' % result_list[i] for i in seen_select_cols]))
        unseen_select_cols = [32]
        print('Unseen:'+ ','.join(['%.5f' % result_list[i] for i in unseen_select_cols]))

    # select_cols = [2, 5, 15, 16, 20, 23, 38, 41]
    select_cols = [2]
    interested_metrics = [result_list[i] for i in select_cols]

    print(f"\nsample-lavel absent/total = {has_absent_cnt}/{len(src_lines)}")
    print(f"sample-level unseen/total = {has_unseen_cnt}/{len(src_lines)}")
    print(f"kp-level absent/total = {num_absent_unique_targets}/{num_absent_unique_targets + num_present_unique_targets}")
    print(f"kp-level unseen/total = {num_unseen_unique_targets}/{num_unseen_unique_targets + num_seen_unique_targets}")
    print('================================Finish evaluate=================================\n')
    return interested_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-pred', type=str, required=True, help="Path of the prediction file.")
    parser.add_argument('-src', type=str, help="Path of the source file.")
    parser.add_argument('-ocr_fn', type=str, help="Path of the ocr file.")
    parser.add_argument('-res_fn', type=str, default='auto_results_new.csv', help="")
    parser.add_argument('-verbose', type=bool, default=False)
    parser.add_argument('-ocr_only', type=bool, default=False)

    opt = parser.parse_args()
    pred_evaluate(opt.pred, opt.src, opt.res_fn, opt.ocr_only, opt.ocr_fn, opt.verbose)
