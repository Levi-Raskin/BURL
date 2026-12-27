#include "ReadCSV.hpp"
#include "Utility.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>

ReadCSV::ReadCSV(std::string filepath, bool rn, bool cn) : readingString(false){
    Utility::Table::Raw t = Utility::Table::read(filepath, ',', rn, cn);
    colnames = t.colnames;
    rownames = t.rownames;
    lineNumbers = t.lines;
    doubleData = Utility::Table::toNumbers(t, filepath, rn);
}

ReadCSV::ReadCSV(std::string filepath, bool rn, bool cn, bool string) : readingString(true) {
    Utility::Table::Raw t = Utility::Table::read(filepath, ',', rn, cn);
    colnames = t.colnames;
    rownames = t.rownames;
    stringData = t.cells;
}

Eigen::MatrixXd ReadCSV::getEigenMat(void){
    scratch = Eigen::MatrixXd::Zero(doubleData.size(), doubleData[0].size());
    for(int i = 0; i < doubleData.size(); i++){
        for(int j = 0; j < doubleData[0].size(); j++){
            scratch(i, j) = doubleData[i][j];
        }
    }
    return scratch;
}

void ReadCSV::print(void){
    if(readingString == false){
        for(int i = 0; i < doubleData.size(); i++){
            for(int j = 0; j < doubleData[0].size(); j++){
                std::cout << doubleData[i][j] << " ";
            }
            std::cout << std::endl;
        }
    }else{
        for(int i = 0; i < stringData.size(); i++){
            for(int j = 0; j < stringData[0].size(); j++){
                std::cout << stringData[i][j] << " ";
            }
            std::cout << std::endl;
        }
    }
    
        
}
