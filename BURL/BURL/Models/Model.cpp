#include <iomanip>
#include <iostream>
#include "Msg.hpp"
#include "Node.hpp"
#include "ParameterTree.hpp"
#include "Model.hpp"


Model::Model(void) : updatedParameter(nullptr) {
}
 
Model::~Model(void) {

}

Tree* Model::getTree(void) {
    for (Parameter* p : parameters)
        {
        ParameterTree* pt = dynamic_cast<ParameterTree*>(p);
        if (pt != nullptr)
            return pt->getTree();
        }
    return nullptr;
}
