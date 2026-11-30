from model_pipeline import prepare_data


def test_prepare_data():
    X_train, X_test, y_train, y_test, _, _ = prepare_data()

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert X_train.shape[1] == X_test.shape[1]
