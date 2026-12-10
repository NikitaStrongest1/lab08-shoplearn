import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_course_check():
    core.check_bellman_backup(bellman_backup)


def test_q_learning_functions_pass_course_check():
    core.check_q_learning(epsilon_greedy, q_update)